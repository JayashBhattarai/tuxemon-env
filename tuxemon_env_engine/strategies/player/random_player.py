# strategies/player/random_player.py
import random
from typing import Optional
from tuxemon_env_engine.strategies.action import Action
from .base_player import BasePlayerStrategy


class RandomPlayerStrategy(BasePlayerStrategy):
    """Randomly selects actions"""

    def select_action(self) -> Optional[Action]:
        actions = self.get_possible_actions()
        return random.choice(actions) if actions else None