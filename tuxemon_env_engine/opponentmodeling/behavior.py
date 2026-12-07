"""Map learned behavior distributions to legal replies in an engine snapshot."""

from collections import defaultdict
from tuxemon_env_engine.config import Config
from tuxemon_env_engine.strategies.player import get_player_strategy
from tuxemon_env_engine.strategies.search import action_key, legal_actions


def action_distribution(team, opponent, styles=None):
    actions = legal_actions(team)
    keys = [action_key(a) for a in actions]
    uniform = {key: 1.0 / len(keys) for key in keys}
    if not styles:
        return uniform
    votes = defaultdict(float)
    mass = sum(max(0.0, float(p)) for name, p in styles.items() if name in Config.PLAYER_STRATEGIES)
    if not mass:
        return uniform
    for style, weight in styles.items():
        if style not in Config.PLAYER_STRATEGIES or weight <= 0:
            continue
        weight /= mass
        if style == "random":
            distribution = uniform
        elif style == "frequent_switch":
            switches = [a for a in actions if a is not None and a.is_switch]
            moves = [a for a in actions if a is not None and a.is_move]
            distribution = defaultdict(float)
            for action in switches:
                distribution[action_key(action)] += 0.4 / len(switches)
            move_mass = 0.6 if switches else 1.0
            if moves:
                for action in moves:
                    distribution[action_key(action)] += move_mass / len(moves)
            else:
                distribution[action_key(None)] += move_mass
        else:
            # These scripts are deterministic given the visible state. Setup's
            # private counter is unknown: use its initial preference as a model.
            policy = get_player_strategy(style, team, opponent)
            distribution = {action_key(policy.select_action()): 1.0}
        for key, probability in distribution.items():
            votes[key] += weight * probability
    # A small uniform component retains alternatives to an overconfident model.
    for key, probability in uniform.items():
        votes[key] += 0.05 * probability
    total = sum(votes.values())
    return {key: value / total for key, value in votes.items()}


class TurnObservation:
    """Capture visible choice and net opposing-party HP loss across a real turn."""

    def __init__(self, observed_team, target_team, action):
        from tuxemon_env_engine.core.type_chart import TypeChart

        self.observed, self.target = observed_team, target_team
        self.before_hp = sum(m.hp for m in target_team.monsters)
        self.before_active = observed_team.active_monster_index
        raw = action.value if hasattr(action, "value") else action
        self.switch = isinstance(raw, int)
        from tuxemon_env_engine.models.base_models import Move
        self.move = raw if isinstance(raw, Move) else None
        self.multiplier = (
            TypeChart().get_move_multiplier(self.move, target_team.active_monster)
            if self.move and target_team.active_monster
            else 1.0
        )

    def finish(self):
        move = self.move
        effect_types = {effect["type"] for effect in move.effects} if move else set()
        return {
            "move_name": move.slug or move.name if move else None,
            "switched": self.switch and self.before_active != self.observed.active_monster_index,
            "damage_percent": max(0, self.before_hp - sum(m.hp for m in self.target.monsters))
            / sum(m.max_hp for m in self.target.monsters)
            * 100,
            "type_effectiveness": self.multiplier,
            "was_status": bool(effect_types & {"give", "remove", "switch_status"}),
            "was_setup": bool(effect_types & {"statchange", "swap_stats", "copy_stats"}),
        }
