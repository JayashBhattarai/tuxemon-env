"""Shared battle rules, independent chance streams and player observations."""
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
import json
import operator
from pathlib import Path
import random
from threading import RLock

import numpy as np

from tuxemon_env_engine.models.enums import StatusCondition
from tuxemon_env_engine.engine.context import catalogue
from tuxemon_env_engine.strategies.rl.encoding import command_slots, encode_state, move_slots
from tuxemon_env_engine.strategies.search import teams
from tuxemon_env_engine.utils.sample_data import create_sample_battle

ASSETS = Path(__file__).parent / "assets"
PLAYERS = ("player_0", "player_1")
LOCK = RLock()
TURN_CAP = 100


@contextmanager
def chance(stream):
    """Run legacy engine draws on a private stream; restore the caller even on error."""
    with LOCK:
        previous = random.getstate()
        random.setstate(stream.getstate())
        try:
            yield
        finally:
            stream.setstate(random.getstate())
            random.setstate(previous)


@lru_cache(None)
def splits():
    return json.loads((ASSETS / "splits.json").read_text())


@lru_cache(None)
def vocabulary():
    return {name: i + 1 for i, name in enumerate(sorted({
        row["slug"] for file, key in (("techniques.json", "techniques"),
                                      ("tuxemon_data.json", "monsters"))
        for row in catalogue(file)[key]
    } | {"active", "opponent", "strike", "beam", "mend", "pressure"}))}


def outcome(battle):
    return int(battle.team2.is_defeated()) - int(battle.team1.is_defeated())


def legal_slots(battle, side):
    return command_slots(teams(battle, side)[0])[0]


def joint_commands(battle, actions):
    if set(actions) != set(PLAYERS):
        raise ValueError("Supply exactly one command per player")
    result = []
    for side, player in enumerate(PLAYERS):
        index = operator.index(actions[player])
        slots = legal_slots(battle, side)
        if index not in slots:
            raise ValueError(f"Illegal slot {index} for {player}")
        result.append(slots[index])
    return result


def observe(battle, side, ended=False):
    own, other = teams(battle, side)
    mask = np.zeros(10, dtype=np.int8)
    if not ended:
        mask[list(legal_slots(battle, side))] = 1
    ids = vocabulary()
    roster = []
    for team in (own, other):
        for monster in team.monsters:
            row = [ids.get(monster.slug, 0), int(team.active_monster is monster),
                   monster.hp, monster.max_hp, monster.melee, monster.ranged,
                   monster.armour, monster.dodge, monster.speed, list(StatusCondition).index(monster.status)]
            for move in move_slots(monster):
                row.extend((ids.get(move.slug, 0), move.cooldown.remaining) if move else (0, 0))
            roster.append(row)
    return {"observation": encode_state(battle, own, other), "action_mask": mask,
            "roster": np.asarray(roster, dtype=np.float32)}


class Session:
    def __init__(self, roster_seed, battle_seed, split="train", *, level=50, teams=None):
        roster_stream = random.Random(roster_seed)
        self.stream = roster_stream if battle_seed is None else random.Random(battle_seed)
        # Sample teams independently of policy and live battle chance.
        with chance(roster_stream):
            data = create_sample_battle(level=level, items_enabled=False, teams=teams)
        self.battle = data.battle
        self.turn_cap = TURN_CAP
        self.split = split

    @classmethod
    def from_position(cls, battle, seed, turn_cap):
        """Evaluator-owned session for an already prepared diagnostic fixture."""
        session = cls.__new__(cls)
        session.battle, session.stream = battle, random.Random(seed)
        session.turn_cap, session.split = turn_cap, "diagnostic"
        return session

    @property
    def done(self):
        return self.battle.is_battle_over() or self.battle.turn > self.turn_cap

    def step(self, actions):
        if self.done:
            raise RuntimeError("Reset the episode before submitting another action")
        commands = joint_commands(self.battle, actions)
        with chance(self.stream):
            self.battle.execute_turn(*(a.value if a is not None else None for a in commands))

    def clone_true_state(self):
        """Evaluator-only replay fork including already drawn chance and future RNG."""
        return deepcopy(self)

