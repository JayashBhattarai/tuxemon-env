"""Low-cost battle heuristics using public accuracy, HP and switch matchups."""

from .base_player import BasePlayerStrategy
from .setup_player import SetupMovePlayerStrategy
from tuxemon_env_engine.core.damage_calculator import DamageCalculator
from tuxemon_env_engine.core.type_chart import TypeChart


def attack_score(actor, target, move):
    if not target or not any(e["type"] == "damage" for e in move.effects):
        return 0.0
    damage, _ = DamageCalculator.calculate(actor, target, move)
    accuracy = move.accuracy / 100
    hp = max(1, target.hp)
    return accuracy * (min(damage, hp) / hp + int(damage >= hp))


def switch_score(monster, target):
    if target is None:
        return 0.0
    chart = TypeChart()
    return (
        (chart.get_matchup_score(monster, target) / chart.get_matchup_score(target, monster))
        * monster.hp
        / monster.max_hp
    )


class TacticalPlayer(BasePlayerStrategy):
    def __init__(self, *args, switch=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.consider_switches = switch

    def select_action(self):
        actions = self.get_possible_actions()
        if not actions:
            return None
        actor, target = self.team.active_monster, self.opponent_team.active_monster
        moves = [a for a in actions if a.is_move]
        best = max(moves, key=lambda a: attack_score(actor, target, a.move), default=None)
        switches = [a for a in actions if a.is_switch]
        if switches and (self.consider_switches or best is None):
            switch = max(
                switches, key=lambda a: switch_score(self.team.monsters[a.switch_index], target)
            )
            reserve = self.team.monsters[switch.switch_index]
            if best is None:
                return switch
            # A switch consumes the current turn and exposes the incoming monster.
            incoming = (
                max((attack_score(target, reserve, m) for m in target.available_moves), default=0.0)
                if target
                else 0.0
            )
            if (
                attack_score(actor, target, best.move) < 0.5
                and switch_score(reserve, target) - incoming > switch_score(actor, target) + 1
            ):
                return switch
        return best or actions[0]


class LimitedSetupPlayer(SetupMovePlayerStrategy):
    """Invest once per active monster while healthy, then prefer accurate damage."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.used = set()
        self.attacker = TacticalPlayer(self.team, self.opponent_team)

    def select_action(self):
        actor = self.team.active_monster
        target = self.opponent_team.active_monster
        if actor and target and actor.instance_id not in self.used and actor.hp > actor.max_hp / 2:
            choices = self._get_setup_moves()
            if (
                choices
                and max(
                    (attack_score(actor, target, m) for m in actor.available_moves), default=0.0
                )
                < 1
            ):
                self.used.add(actor.instance_id)
                return choices[0]
        return self.attacker.select_action()
