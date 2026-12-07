# strategies/player/type_effective_player.py
from typing import Optional
from tuxemon_env_engine.strategies.action import Action
from .base_player import BasePlayerStrategy
from tuxemon_env_engine.core.type_chart import TypeChart


class TypeEffectivenessPlayerStrategy(BasePlayerStrategy):
    """Considers type effectiveness when choosing moves"""

    def __init__(self, team, opponent_team):
        super().__init__(team, opponent_team)
        self.type_chart = TypeChart()

    def select_action(self) -> Optional[Action]:
        if not self.team.active_monster or self.team.active_monster.hp <= 0:
            actions = self.get_possible_actions()
            switches = [a for a in actions if a.is_switch]
            return switches[0] if switches else None

        actions = self.get_possible_actions()
        moves = [a for a in actions if a.is_move]

        if not moves or not self.opponent_team.active_monster:
            return None

        # Score each move by damage * type effectiveness
        def score_move(action):
            damage = self._calculate_raw_damage(
                action.move, self.team.active_monster, self.opponent_team.active_monster
            )
            type_mult = self.type_chart.get_move_multiplier(
                action.move, self.opponent_team.active_monster
            )
            return damage * type_mult

        best_move = max(moves, key=score_move)
        return best_move
