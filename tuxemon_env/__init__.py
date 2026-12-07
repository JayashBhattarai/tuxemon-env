"""Headless Tuxemon battle environments for reinforcement learning and search."""
from gymnasium.envs.registration import register

from .envs import BattleEnv, BattleParallelEnv

register(id="TuxemonBattle-v0", entry_point="tuxemon_env.envs:BattleEnv")

__version__ = "0.1.0"
__all__ = ["BattleEnv", "BattleParallelEnv"]
