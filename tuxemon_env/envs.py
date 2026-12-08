"""Parallel two-player environment and a single-agent Gymnasium adapter."""
import random
from copy import deepcopy
import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils import seeding
import numpy as np
from pettingzoo import ParallelEnv

from .planning import sample_consistent_state
from .session import PLAYERS, Session, observe, outcome, splits


class CommandSpace(spaces.Discrete):
    """Default random samples respect the current decision's legal slots."""
    current_mask = None

    def sample(self, mask=None):
        return super().sample(mask=self.current_mask if mask is None else mask)


class BattleParallelEnv(ParallelEnv):
    choose_replacements = False
    metadata = {"name": "tuxemon_3v3_v0", "render_modes": [], "is_parallelizable": True}
    possible_agents = list(PLAYERS)
    render_mode = None

    def __init__(self, split="train", *, level=50, teams=None):
        if split not in splits():
            raise ValueError(f"Unknown split {split}")
        self.split = split
        self.level = level
        self.teams = deepcopy(teams)
        self.agents = []
        self._rng, _ = seeding.np_random(None)
        self.action_spaces = {p: CommandSpace(10) for p in PLAYERS}
        self.observation_spaces = {p: spaces.Dict({
            "observation": spaces.Box(-np.inf, np.inf, (52,), np.float32),
            "roster": spaces.Box(-np.inf, np.inf, (6, 22), np.float32),
            "action_mask": spaces.MultiBinary(10),
        }) for p in PLAYERS}

    def action_space(self, agent):
        return self.action_spaces[agent]

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def reset(self, seed=None, options=None):
        options = options or {}
        if seed is not None:
            self._rng, _ = seeding.np_random(seed)
        pool = splits()[self.split]
        research_seed = options.get("research_seed")
        if research_seed is None:
            index = options.get("fixture")
            if index is None:
                index = int(self._rng.integers(len(pool)))
            if not 0 <= index < len(pool):
                raise ValueError("Invalid roster fixture")
            roster_seed = pool[index]
            battle_seed = int(self._rng.integers(2**32))
        else:
            if type(research_seed) is not int or options.get("fixture") is not None:
                raise ValueError("research_seed requires an integer and excludes fixture")
            index, roster_seed, battle_seed = None, research_seed, None
        self._session = Session(roster_seed, battle_seed, self.split,
                                level=options.get("level", self.level),
                                teams=options.get("teams", self.teams))
        self._session.battle.choose_replacements = self.choose_replacements
        self._roster_seed, self._battle_seed = roster_seed, battle_seed
        self.agents = list(PLAYERS)
        self._fixture = index
        return self._observations(), self._infos()

    def _infos(self):
        battle = self._session.battle
        return {p: {"fixture": self._fixture, "level": battle.level, "split": self.split,
                    "roster_seed": self._roster_seed, "battle_seed": self._battle_seed,
                    "phase": "replacement" if not self._session.done and getattr(battle, "awaiting_replacement", False)
                    else "finished" if self._session.done else "turn"}
                for p in PLAYERS}

    def _observations(self):
        observations = {p: observe(self._session.battle, i, self._session.done)
                        for i, p in enumerate(PLAYERS)}
        for p, obs in observations.items():
            self.action_spaces[p].current_mask = obs["action_mask"].copy()
        return observations

    def planning_state(self, agent, rng):
        return sample_consistent_state(self._session, agent, rng)

    def step(self, actions):
        self._session.step(actions)
        terminal = self._session.battle.is_battle_over()
        truncated = self._session.done and not terminal
        score = outcome(self._session.battle)
        result = (self._observations(), dict(zip(PLAYERS, (score, -score))),
                  dict.fromkeys(PLAYERS, terminal), dict.fromkeys(PLAYERS, truncated),
                  self._infos())
        if self._session.done:
            self.agents = []
        return result


class BattleEnv(gym.Env):
    """Opponent callable takes its own observation and a private random.Random."""
    metadata = BattleParallelEnv.metadata
    render_mode = None
    parallel_class = BattleParallelEnv

    def __init__(self, opponent=None, side=0, split="train", *, level=50, teams=None):
        if side not in (0, 1):
            raise ValueError("side must be 0 or 1")
        self.parallel = self.parallel_class(split, level=level, teams=teams)
        self.player, self.other = PLAYERS[side], PLAYERS[1-side]
        self.opponent = opponent or self._random_opponent
        self.action_space = self.parallel.action_space(self.player)
        self.observation_space = self.parallel.observation_space(self.player)

    @staticmethod
    def _random_opponent(observation, rng):
        return rng.choice(np.flatnonzero(observation["action_mask"]))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._opponent_rng = random.Random(int(self.np_random.integers(2**32)))
        self._obs, info = self.parallel.reset(seed=seed, options=options)
        return self._obs[self.player], info[self.player]

    def step(self, action):
        if not self.parallel.agents or not self.action_space.contains(action) or not self._obs[self.player]["action_mask"][action]:
            raise ValueError("Expected a legal command in an active episode")
        reply = self.opponent(self._obs[self.other], self._opponent_rng)
        self._obs, rewards, terms, truncs, info = self.parallel.step({
            self.player: action, self.other: reply})
        p = self.player
        return self._obs[p], rewards[p], terms[p], truncs[p], info[p]


class FactoryParallelEnv(BattleParallelEnv):
    """Set-style singles with explicit, simultaneous replacement decisions."""
    choose_replacements = True
    metadata = {**BattleParallelEnv.metadata, "name": "tuxemon_factory_v1"}


class FactoryEnv(BattleEnv):
    parallel_class = FactoryParallelEnv
    metadata = FactoryParallelEnv.metadata

