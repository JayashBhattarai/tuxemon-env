# strategies/player/frequent_switch_player.py
import random
from typing import Optional
from tuxemon_env_engine.strategies.action import Action
from .base_player import BasePlayerStrategy


class FrequentSwitcherStrategy(BasePlayerStrategy):
    """Frequently switches monsters"""

    def __init__(self, team, opponent_team, switch_probability: float = 0.4):
        super().__init__(team, opponent_team)
        self.switch_probability = switch_probability

    def select_action(self) -> Optional[Action]:
        # Always switch if current monster is fainted
        if not self.team.active_monster or self.team.active_monster.hp <= 0:
            actions = self.get_possible_actions()
            switches = [a for a in actions if a.is_switch]
            return switches[0] if switches else None

        actions = self.get_possible_actions()

        # Randomly decide to switch
        if random.random() < self.switch_probability:
            switches = [a for a in actions if a.is_switch]
            if switches:
                return random.choice(switches)

        # Otherwise use a random move
        moves = [a for a in actions if a.is_move]
        return random.choice(moves) if moves else None