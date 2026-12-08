"""Planning on complete engine snapshots; no second implementation of combat rules."""

from copy import deepcopy
import random
import time

from tuxemon_env_engine.config import Config
from tuxemon_env_engine.strategies.action import Action


PRESETS = {
    "quick": dict(transitions=36, samples=1, depth=1, iterations=12, rollout=2),
    "standard": dict(transitions=240, samples=2, depth=2, iterations=80, rollout=3),
}


def settings():
    return PRESETS[Config.SEARCH_BUDGET]


def action_key(action):
    if action is None:
        return ("wait", None)
    if isinstance(action, Action):
        action = action.value
    from tuxemon_env_engine.engine.items import ItemChoice

    if isinstance(action, ItemChoice):
        return ("item", action)
    return ("switch", action) if isinstance(action, int) else ("move", action.instance_id)


def legal_actions(team):
    """A forced wait is represented explicitly so queued actions can still resolve."""
    replacements = getattr(team, "replacement_indices", None)
    if replacements is not None:
        return [Action(True, i) for i in replacements] or [None]
    if team.active_monster is None:
        # Entry damage can KO a replacement before the next decision. The
        # official engine leaves that slot until the following HP check; wait.
        return [None]
    actions = [Action(False, move) for move in team.active_monster.available_moves]
    if team.can_switch:
        actions.extend(
            Action(True, i)
            for i, monster in enumerate(team.monsters)
            if monster.hp > 0 and i != team.active_monster_index
        )
    from tuxemon_env_engine.engine.items import item_actions

    actions.extend(Action(False, item) for item in item_actions(team))
    if team.opponent_team is not None and team.opponent_team.active_monster is None:
        # Deterministic scripts may pass while the opposing field awaits cleanup.
        actions.append(None)
    return actions or [None]


def resolve_action(team, key):
    if key[0] == "wait":
        return None
    for action in legal_actions(team):
        if action_key(action) == key:
            return action
    raise ValueError("Search action is not legal in this snapshot: %r" % (key,))


def teams(battle, side):
    return (battle.team1, battle.team2) if side == 0 else (battle.team2, battle.team1)


def terminal(battle):
    return battle.is_battle_over() or getattr(battle, "turn", 1) > Config.MAX_TURNS


def evaluate(battle, side):
    own, other = teams(battle, side)
    if own.is_defeated() and other.is_defeated():
        return 0.0
    if own.is_defeated():
        return -1.0
    if other.is_defeated():
        return 1.0
    if terminal(battle):
        return 0.0

    def strength(team):
        return sum(0.6 * max(0, m.hp) / m.max_hp + 0.4 * (m.hp > 0) for m in team.monsters) / len(
            team.monsters
        )

    return 0.9 * (strength(own) - strength(other))


def transition(battle, side, own_key, opponent_key, seed, sample_hidden=False):
    """Copy the entire graph, including session, queue and canonical adapters.

    Rebuilding a BattleSimulator from teams would lose pending actions and tick
    recharge twice. Never do that here. Engine randomness is local to this branch.
    """
    return _advance(deepcopy(battle), side, own_key, opponent_key, seed, sample_hidden)


def _advance(clone, side, own_key, opponent_key, seed, sample_hidden):
    """Advance an exclusively owned simulation state, preserving the external RNG."""
    own, other = teams(clone, side)
    actions = (resolve_action(own, own_key), resolve_action(other, opponent_key))
    previous = random.getstate()
    try:
        random.seed(seed)
        if sample_hidden:
            # The engine pre-draws accuracy at the decision boundary. Those
            # rolls are not observable to a player: sample them without running
            # decision hooks or ticking recharge again. Likewise, a pending
            # action's unobserved tie-break draw is not privileged information.
            for monster in clone.active_monsters:
                clone.set_tech_hit(monster)
            for _, pending in clone.action_queue.pending:
                pending.sub_priority = random.random()
        clone.execute_turn(*(actions if side == 0 else actions[::-1]))
    finally:
        random.setstate(previous)
    return clone


class BudgetExceeded(Exception):
    pass


class Planner:
    def __init__(self, policy, time_limit=None):
        if policy.battle is None:
            raise RuntimeError("Bind the live battle with ai.bind_battle(battle) before searching")
        self.root = policy.battle
        self.side = 0 if policy.team is self.root.team1 else 1
        self.rng = random.Random(random.getrandbits(64))
        self.limit = policy.max_transitions
        self.count = 0
        self.deadline = float("inf") if time_limit is None else time.monotonic() + time_limit
        # Freeze the style posterior for this decision. Forecasts never train OM.
        self.styles = policy.opponent_distribution()
        self.action_model = (
            deepcopy(policy.opponent_model)
            if hasattr(policy.opponent_model, "predict_actions")
            else None
        )
        if self.action_model is not None:
            self.styles = {"direct_action_model": 1.0}

    def step(self, battle, action, reply, seed=None):
        return self._step(transition, battle, action, reply, seed)

    def rollout_step(self, battle, action, reply):
        # The root belongs to the live game. All subsequent states on this
        # linear rollout belong exclusively to this MCTS iteration.
        advance = transition if battle is self.root else _advance
        return self._step(advance, battle, action, reply, None)

    def _step(self, advance, battle, action, reply, seed):
        if self.count >= self.limit or time.monotonic() >= self.deadline:
            raise BudgetExceeded
        self.count += 1
        return advance(
            battle,
            self.side,
            action,
            reply,
            self.rng.getrandbits(64) if seed is None else seed,
            sample_hidden=True,
        )

    def replies(self, battle):
        from tuxemon_env_engine.opponentmodeling.behavior import action_distribution

        own, other = teams(battle, self.side)
        if self.action_model is not None:
            if hasattr(self.action_model, "predict_at_turn"):
                return self.action_model.predict_at_turn(other, own, battle.turn)
            return self.action_model.predict_actions(other, own)
        return action_distribution(other, own, self.styles)

    def sample_reply(self, battle):
        choices = self.replies(battle)
        return self.rng.choices(list(choices), weights=list(choices.values()))[0]

    def actions(self, battle):
        return [action_key(a) for a in legal_actions(teams(battle, self.side)[0])]

    def finish(self, policy, key):
        policy.nodes_evaluated = self.count
        return resolve_action(policy.team, key)
