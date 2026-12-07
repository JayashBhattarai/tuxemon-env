# strategies/player/base_player.py
from ..base import BaseAI
from tuxemon_env_engine.models.base_models import Monster, Move
from tuxemon_env_engine.core.damage_calculator import DamageCalculator


class BasePlayerStrategy(BaseAI):
    """Base class for player strategies (test opponents)"""

    def _calculate_raw_damage(self, move: Move, attacker: Monster, defender: Monster) -> float:
        """Basic damage without type effectiveness"""
        if attacker is None or defender is None:
            return 0.0
        return DamageCalculator.raw_damage(attacker, defender, move)
