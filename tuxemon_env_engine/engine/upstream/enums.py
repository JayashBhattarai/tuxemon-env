# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
# Adapted for headless battles; see manifest.json and README.md.
from __future__ import annotations
from enum import Enum
class PlagueType(str, Enum):
    INOCULATED = "inoculated"
    INFECTED = "infected"
    CARRIER = "carrier"
    RECOVERED = "recovered"


class Comparison(str, Enum):
    LESS_THAN = "less_than"
    LESS_OR_EQUAL = "less_or_equal"
    GREATER_THAN = "greater_than"
    GREATER_OR_EQUAL = "greater_or_equal"
    EQUALS = "equals"
    NOT_EQUALS = "not_equals"


class TargetType(str, Enum):
    ENEMY_MONSTER = "enemy_monster"
    OWN_MONSTER = "own_monster"
    ENEMY_TEAM = "enemy_team"
    OWN_TEAM = "own_team"
    ENEMY_TRAINER = "enemy_trainer"
    OWN_TRAINER = "own_trainer"


class EffectPhase(Enum):
    CHECK_PARTY_HP = "check_party_hp"
    DEFAULT = "default"
    ENQUEUE_ITEM = "enqueue_item"
    ON_END = "on_end"
    ON_FAINT = "on_faint"
    ON_START = "on_start"
    ON_DECISION = "on_decision"
    PERFORM_ITEM = "perform_item"
    PERFORM_STATUS = "perform_status"
    PERFORM_TECH = "perform_tech"
    PRE_CHECKING = "pre_checking"
    SWAP_MONSTER = "swap_monster"
    ON_STEP_INTERVAL = "on_step_interval"


class Range(str, Enum):
    special = "special"
    melee = "melee"
    ranged = "ranged"
    touch = "touch"
    reach = "reach"
    reliable = "reliable"


class StackingMode(str, Enum):
    ADDITIVE = "additive"
    MULTIPLICATIVE = "multiplicative"
    OVERRIDE = "override"


class SpeedLabel(str, Enum):
    EXTREMELY_SLOW = "extremely_slow"
    VERY_SLOW = "very_slow"
    SLOW = "slow"
    NORMAL = "normal"
    FAST = "fast"
    VERY_FAST = "very_fast"
    EXTREMELY_FAST = "extremely_fast"

    @property
    def numeric_value(self) -> int:
        return {
            SpeedLabel.EXTREMELY_SLOW: -3,
            SpeedLabel.VERY_SLOW: -2,
            SpeedLabel.SLOW: -1,
            SpeedLabel.NORMAL: 0,
            SpeedLabel.FAST: 1,
            SpeedLabel.VERY_FAST: 2,
            SpeedLabel.EXTREMELY_FAST: 3,
        }[self]

    @classmethod
    def from_numeric(cls, value: int) -> SpeedLabel:
        for label in cls:
            if label.numeric_value == value:
                return label
        return cls.NORMAL


class CategoryStatus(str, Enum):
    NEGATIVE = "negative"
    POSITIVE = "positive"
    NEUTRAL = "neutral"


class ResponseStatus(str, Enum):
    REPLACED = "replaced"
    REMOVED = "removed"
    STACKED = "stacked"
    BLOCKED = "blocked"


class BlockedReason(str, Enum):
    IMMUNE = "immune"
    IMMUNE_BY_ITEM = "immune_by_item"
    ALREADY_PRESENT = "already_present"
    REPLACED = "replaced"
    REMOVED = "removed"
    NO_EFFECT = "no_effect"

