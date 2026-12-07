"""Open-loop UCT planners with stochastic, complete engine turns."""

import math
from copy import copy
from dataclasses import dataclass, field
from functools import partial
from .base_enemy import BaseEnemyAI
from tuxemon_env_engine.core.damage_calculator import DamageCalculator
from tuxemon_env_engine.engine.adapters import Monster, Technique
from tuxemon_env_engine.strategies.search import terminal
from tuxemon_env_engine.strategies.search import (
    Planner,
    BudgetExceeded,
    action_key,
    legal_actions,
    teams,
    evaluate,
    settings,
)

COOLDOWN_SCORE_WEIGHT = 0.12
COOLDOWN_SCORE_DISCOUNT = 0.70
COOLDOWN_SCORE_TICKS = 2


def attack_potential(actor, target):
    """Best discounted direct damage, as a fraction of the target's maximum HP."""
    if actor.out_of_range or actor.is_charging or actor.locked_turns_left:
        return 0.0

    candidates = [(move, 0) for move in actor.available_moves]
    target_view = Monster(target)
    for move in actor.moves:
        if not move.is_recharging or not move.runtime_supported:
            continue
        timer = copy(move.cooldown)
        for ticks in range(1, COOLDOWN_SCORE_TICKS + 1):
            timer.tick()
            if timer.is_ready:
                if Technique(move).validate_monster(None, target_view):
                    candidates.append((move, ticks))
                break

    best = 0.0
    for move, ticks in candidates:
        technique = Technique(move)
        if not technique.target.get("enemy_monster") or not technique.has_effect("damage"):
            continue
        damage, _ = DamageCalculator.calculate(actor, target, move)
        expected_damage = min(damage, target.hp) * move.accuracy / 100
        best = max(best, expected_damage / target.max_hp * COOLDOWN_SCORE_DISCOUNT**ticks)
    return best


def newly_ready_attacks(previous, current, target):
    """Find strong direct attacks whose cooldown ended on the last transition."""
    if previous is None or current is None or target is None:
        return set()
    if previous.instance_id != current.instance_id:
        return set()
    recharging = {m.instance_id for m in previous.moves if m.is_recharging}
    if not recharging:
        return set()
    ready = current.available_moves
    if not any(m.instance_id in recharging for m in ready):
        return set()
    damage = {
        m.instance_id: DamageCalculator.expected_damage(current, target, m)
        for m in ready
        if Technique(m).target.get("enemy_monster") and Technique(m).has_effect("damage")
    }
    previous_best = max(
        (value for key, value in damage.items() if key not in recharging), default=0.0
    )
    threshold = previous_best + 0.15 * target.max_hp
    return {key for key in recharging if damage.get(key, 0.0) >= threshold}


@dataclass
class MCTSNode:
    visits: int = 0
    value: float = 0.0
    children: dict = field(default_factory=dict)

    def ucb_score(self, parent_visits, exploration=1.41, sign=1):
        if self.visits == 0:
            return float("inf")
        return sign * self.value / self.visits + exploration * math.sqrt(
            math.log(max(1, parent_visits)) / self.visits
        )


@dataclass
class DecoupledNode(MCTSNode):
    opponent: MCTSNode = field(default_factory=MCTSNode)
    joint_children: dict = field(default_factory=dict)


class MonteCarloRolloutAI(BaseEnemyAI):
    """Own-action and opponent-reply UCT nodes; each transition resolves both.

    Nodes represent action histories. Simulations sample new stochastic state
    trajectories and check legality at every turn. With an OM, replies follow
    its distribution instead of adversarial UCT.
    """

    node_class = MCTSNode

    def __init__(
        self,
        team,
        opponent_team,
        opponent_model=None,
        num_iterations=None,
        rollout_depth=None,
        exploration=1.41,
        *,
        horizon="fixed",
        cooldown_scoring=False,
        private_rollout=False,
        budget_multiplier=1,
    ):
        super().__init__(team, opponent_team, opponent_model)
        self.num_iterations = settings()["iterations"] if num_iterations is None else num_iterations
        if not isinstance(budget_multiplier, int) or budget_multiplier < 1:
            raise ValueError("budget_multiplier must be a positive integer")
        self.max_transitions *= budget_multiplier
        self.num_iterations *= budget_multiplier
        self.rollout_depth = settings()["rollout"] if rollout_depth is None else rollout_depth
        self.exploration = exploration
        if horizon not in ("fixed", "deep", "gap", "cooldown", "ready"):
            raise ValueError(f"Unknown MCTS horizon: {horizon}")
        if private_rollout and horizon == "ready":
            raise ValueError("Ready-move detection requires separate before and after states")
        self.private_rollout = private_rollout
        self.horizon = horizon
        self.cooldown_scoring = cooldown_scoring
        self.extra_turns = 2
        self.extension_transitions = 0
        if self.num_iterations < 1 or self.rollout_depth < 1:
            raise ValueError("num_iterations and rollout_depth must be positive")

    def _choose(self, planner, node, keys, sign):
        fresh = [key for key in keys if key not in node.children or not node.children[key].visits]
        if fresh:
            key = planner.rng.choice(fresh)
        else:
            key = max(
                keys,
                key=lambda key: node.children[key].ucb_score(node.visits, self.exploration, sign),
            )
        return key, node.children.setdefault(key, MCTSNode())

    def _select_pair(self, planner, node, state):
        action, reply_node = self._choose(planner, node, planner.actions(state), 1)
        return self._select_reply(planner, state, action, reply_node)

    def _select_reply(self, planner, state, action, reply_node):
        if planner.styles:
            reply = planner.sample_reply(state)
            child = reply_node.children.setdefault(reply, MCTSNode())
        else:
            reply_keys = [action_key(a) for a in legal_actions(teams(state, planner.side)[1])]
            reply, child = self._choose(planner, reply_node, reply_keys, -1)
        return action, reply, child, (reply_node, child)

    def _extension(self, state, root, root_actions):
        if self.horizon == "deep":
            return self.extra_turns
        if self.horizon == "gap":
            if root_actions == 1:
                return 0
            visited = [child for child in root.children.values() if child.visits]
            if len(visited) < root_actions:
                return self.extra_turns
            values = sorted((child.value / child.visits for child in visited), reverse=True)
            return self.extra_turns if values[0] - values[1] <= 0.05 else 0
        first, second = state.team1.active_monster, state.team2.active_monster
        if first is None or second is None:
            return 0
        return max(self._unlock_extension(first, second), self._unlock_extension(second, first))

    def _unlock_extension(self, actor, target):
        """Forecast a stronger direct attack if the current active stays in."""
        if actor.out_of_range or actor.is_charging or actor.locked_turns_left:
            return 0
        target_view = Monster(target)
        unlocking_damage = 0.0
        for move in actor.moves:
            if not move.is_recharging or not move.runtime_supported:
                continue
            timer = copy(move.cooldown)
            timer.tick()
            if not timer.is_ready:
                continue
            technique = Technique(move)
            if not technique.target.get("enemy_monster") or not technique.has_effect("damage"):
                continue
            if technique.validate_monster(None, target_view):
                unlocking_damage = max(
                    unlocking_damage, DamageCalculator.expected_damage(actor, target, move)
                )
        if not unlocking_damage:
            return 0
        ready_damage = max(
            (
                DamageCalculator.expected_damage(actor, target, move)
                for move in actor.available_moves
                if Technique(move).target.get("enemy_monster")
                and Technique(move).has_effect("damage")
            ),
            default=0.0,
        )
        return self.extra_turns if unlocking_damage >= ready_damage + 0.15 * target.max_hp else 0

    def _leaf_value(self, state, side):
        score = evaluate(state, side)
        if not self.cooldown_scoring or terminal(state):
            return score
        own, other = (team.active_monster for team in teams(state, side))
        if own is None or other is None:
            return score
        return score + COOLDOWN_SCORE_WEIGHT * (
            attack_potential(own, other) - attack_potential(other, own)
        )

    def _extend_ready(self, planner, previous, state):
        if planner.count >= planner.limit:
            return state
        parties = teams(state, planner.side)
        own, other = (team.active_monster for team in parties)
        before_own, before_other = (team.active_monster for team in teams(previous, planner.side))
        ready = (
            newly_ready_attacks(before_own, own, other),
            newly_ready_attacks(before_other, other, own),
        )
        if not any(ready):
            return state

        action = planner.rng.choice(planner.actions(state))
        reply = planner.sample_reply(state)
        next_state = planner.step(state, action, reply)
        self.extension_transitions += 1
        for party, next_party, command, keys in zip(
            parties, teams(next_state, planner.side), (action, reply), ready
        ):
            if command[0] != "move" or command[1] not in keys:
                continue
            self.ready_move_commands += 1
            move = next(m for m in party.active_monster.moves if m.instance_id == command[1])
            actor_after = next_party.monsters[party.active_monster_index]
            self.ready_move_attempts += any(
                m.instance_id == move.instance_id and m.attempts > move.attempts
                for m in actor_after.moves
            )
        return next_state

    def select_action(self):
        planner = Planner(self)
        root = self.node_class()
        self.extension_transitions = 0
        self.ready_move_commands = 0
        self.ready_move_attempts = 0
        step = planner.rollout_step if self.private_rollout else planner.step
        detect_ready = self.horizon == "ready"
        root_actions = len(planner.actions(planner.root)) if self.horizon == "gap" else 0
        for _ in range(self.num_iterations):
            state, node, path = planner.root, root, [root]
            try:
                for depth in range(self.rollout_depth):
                    if terminal(state):
                        break
                    action, reply, child, visited = self._select_pair(planner, node, state)
                    previous, state = state, step(state, action, reply)
                    path.extend(visited)
                    node = child
                    if child.visits == 0:
                        for _ in range(depth + 1, self.rollout_depth):
                            if terminal(state):
                                break
                            previous, state = (
                                state,
                                step(
                                    state,
                                    planner.rng.choice(planner.actions(state)),
                                    planner.sample_reply(state),
                                ),
                            )
                        break
                if detect_ready and not terminal(state):
                    state = self._extend_ready(planner, previous, state)
                elif self.horizon != "fixed" and not terminal(state):
                    extra = self._extension(state, root, root_actions)
                    extra = min(extra, planner.limit - planner.count)
                    for _ in range(extra):
                        if terminal(state):
                            break
                        state = step(
                            state,
                            planner.rng.choice(planner.actions(state)),
                            planner.sample_reply(state),
                        )
                        self.extension_transitions += 1
            except BudgetExceeded:
                break  # Discard incomplete iterations.
            reward = self._leaf_value(state, planner.side)
            for visited in path:
                visited.visits += 1
                visited.value += reward
        self.root = root
        visited = {key: node for key, node in root.children.items() if node.visits}
        best = self._recommend(visited) if visited else planner.actions(planner.root)[0]
        return planner.finish(self, best)

    def _recommend(self, visited):
        return max(
            visited,
            key=lambda key: (visited[key].visits, visited[key].value / visited[key].visits),
        )


class RootHalvingMCTS(MonteCarloRolloutAI):
    """Balance visits within each elimination round at the root."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, private_rollout=True, **kwargs)

    def select_action(self):
        self.remaining = []
        self.round_end = 0
        return super().select_action()

    def _select_pair(self, planner, node, state):
        if state is not planner.root:
            return super()._select_pair(planner, node, state)
        if not self.remaining:
            self.remaining = planner.actions(state)
            planner.rng.shuffle(self.remaining)
        if node.visits >= self.round_end:
            if node.visits and len(self.remaining) > 1:
                self.remaining.sort(
                    key=lambda a: node.children[a].value / node.children[a].visits, reverse=True
                )
                self.remaining = self.remaining[: (len(self.remaining) + 1) // 2]
            count = len(self.remaining)
            rounds = max(1, math.ceil(math.log2(count)))
            quota = max(1, (self.num_iterations - node.visits) // (count * rounds))
            self.round_end = node.visits + count * quota
        action = min(
            self.remaining, key=lambda a: node.children[a].visits if a in node.children else 0
        )
        reply_node = node.children.setdefault(action, MCTSNode())
        return self._select_reply(planner, state, action, reply_node)

    def _recommend(self, visited):
        return max(
            (a for a in self.remaining if a in visited),
            key=lambda a: visited[a].value / visited[a].visits,
        )


class DecoupledUCT(MonteCarloRolloutAI):
    """Select commands from separate UCT statistics, then traverse their joint edge."""

    node_class = DecoupledNode

    def _select_pair(self, planner, node, state):
        action, own_stat = self._choose(planner, node, planner.actions(state), 1)
        if planner.styles:
            reply = planner.sample_reply(state)
            opponent_stat = node.opponent.children.setdefault(reply, MCTSNode())
        else:
            reply_keys = [action_key(a) for a in legal_actions(teams(state, planner.side)[1])]
            # The opponent uses one bandit for this position, shared by every
            # candidate own command. Values are stored from our perspective.
            reply, opponent_stat = self._choose(planner, node.opponent, reply_keys, -1)

        key = (action, reply)
        child = node.joint_children.get(key)
        if child is None:
            child = node.joint_children[key] = self.node_class()
        return action, reply, child, (own_stat, node.opponent, opponent_stat, child)


MCTS_VARIANTS = {
    "mcts-halving": RootHalvingMCTS,
    "mcts-fast-2x": partial(MonteCarloRolloutAI, private_rollout=True, budget_multiplier=2),
    "mcts-fast": partial(MonteCarloRolloutAI, private_rollout=True),
    "mcts-duct": DecoupledUCT,
    "mcts-deep": partial(MonteCarloRolloutAI, horizon="deep"),
    "mcts-gap": partial(MonteCarloRolloutAI, horizon="gap"),
    "mcts-cooldown": partial(MonteCarloRolloutAI, horizon="cooldown"),
    "mcts-just-ready": partial(MonteCarloRolloutAI, horizon="ready"),
    "mcts-cooldown-score": partial(MonteCarloRolloutAI, cooldown_scoring=True),
}
