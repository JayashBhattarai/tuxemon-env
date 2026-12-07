# strategies/player/max_damage_player.py
from typing import Optional
from tuxemon_env_engine.strategies.action import Action
from .base_player import BasePlayerStrategy


class MaxDamagePlayerStrategy(BasePlayerStrategy):
    """Always chooses move with highest raw damage"""

    def select_action(self) -> Optional[Action]:
        # If current monster is fainted, switch
        if not self.team.active_monster or self.team.active_monster.hp <= 0:
            actions = self.get_possible_actions()
            switches = [a for a in actions if a.is_switch]
            return switches[0] if switches else None

        # Calculate damage for each move
        actions = self.get_possible_actions()
        moves = [a for a in actions if a.is_move]

        if not moves:
            return None

        best_move = max(moves, key=lambda a: self._calculate_raw_damage(
            a.move, self.team.active_monster, self.opponent_team.active_monster
        ))

        return best_move