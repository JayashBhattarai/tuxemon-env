"""Fixed Tuxemon singles adaptations of published battle-benchmark opponents."""

from tuxemon_env_engine.core.damage_calculator import DamageCalculator
from tuxemon_env_engine.core.type_chart import TypeChart
from .base_player import BasePlayerStrategy


class MaxBasePowerPlayer(BasePlayerStrategy):
    def select_action(self):
        actions = self.get_possible_actions()
        moves = (action for action in actions if action.is_move)
        return max(moves, key=lambda a: a.move.power, default=next(iter(actions), None))


class DamageGruntPlayer(BasePlayerStrategy):
    """Prefer on-hit direct damage. Use the public type matchup for a forced switch."""

    def choose_move(self, moves, actor, target):
        def damage(action):
            if target is None or not any(e["type"] == "damage" for e in action.move.effects):
                return 0
            return DamageCalculator.calculate(actor, target, action.move)[0]

        return max(moves, key=damage)

    def select_action(self):
        actions = self.get_possible_actions()
        moves = [a for a in actions if a.is_move]
        target = self.opponent_team.active_monster
        if moves:
            return self.choose_move(moves, self.team.active_monster, target)
        switches = [a for a in actions if a.is_switch]
        if switches and target is not None:
            chart = TypeChart()

            def matchup(action):
                reserve = self.team.monsters[action.switch_index]
                return chart.get_matchup_score(reserve, target) / chart.get_matchup_score(
                    target, reserve
                )

            return max(switches, key=matchup)
        return next(iter(actions), None)


def affects_user(move, effect_type):
    own = {"own_monster", "own_team", "own_trainer"}
    for effect in move.effects:
        if effect["type"] == effect_type:
            targets = effect.get("parameters") or [k for k, v in move.target.items() if v]
            if any(t in own for group in targets for t in group.split(":")):
                return True
    return False


class HealthGymLeaderPlayer(DamageGruntPlayer):
    """Add low-HP recovery and one healthy setup attempt per monster per battle."""

    def __init__(self, team, opponent_team):
        super().__init__(team, opponent_team)
        self.setup_attempted = set()

    def reset(self):
        self.setup_attempted.clear()

    def choose_move(self, moves, actor, target):
        if actor.hp <= actor.max_hp / 3:
            heals = [
                a for a in moves if a.move.healing_power > 0 and affects_user(a.move, "healing")
            ]
            if heals:
                return max(heals, key=lambda a: a.move.healing_power * a.move.accuracy)
        if actor.hp >= 0.75 * actor.max_hp and actor.instance_id not in self.setup_attempted:
            for a in moves:
                modifiers = a.move.source_data.get("stat_modifiers") or {}
                if affects_user(a.move, "statchange") and any(
                    m.get("step", 0) > 0 for m in modifiers.values()
                ):
                    self.setup_attempted.add(actor.instance_id)
                    return a
        return super().choose_move(moves, actor, target)
