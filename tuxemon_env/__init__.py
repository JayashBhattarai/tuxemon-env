"""Headless Tuxemon battle environments for reinforcement learning and search."""
from gymnasium.envs.registration import register

from .envs import BattleEnv, BattleParallelEnv, FactoryEnv, FactoryParallelEnv

register(id="TuxemonBattle-v0", entry_point="tuxemon_env.envs:BattleEnv")
register(id="TuxemonFactory-v1", entry_point="tuxemon_env.envs:FactoryEnv")

__version__ = "1.0.0"
__all__ = ["BattleEnv", "BattleParallelEnv", "FactoryEnv", "FactoryParallelEnv"]
