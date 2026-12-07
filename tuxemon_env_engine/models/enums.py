from enum import Enum


class MonsterState(Enum):
    """Represents the current state of a monster in battle"""

    ACTIVE = "active"  # Monster can fight
    FAINTED = "fainted"  # Monster is defeated


class StatusCondition(Enum):
    """Represents status conditions that can affect monsters"""

    NONE = "none"
    # Slugs map to the pinned status definitions; behavior lives in the engine.
    EXHAUSTED = "exhausted"
    CHARGING = "charging"
    HARD_SHELL = "hardshell"
    DIEHARD = "diehard"
    BURN = "burn"
    GRABBED = "grabbed"
    STUCK = "stuck"
    POISON = "poison"
    RECOVERING = "recover"
    SNIPING = "sniping"
    SOFTENED = "softened"
    FOCUSED = "focused"
    BLINDED = "blinded"
    CHARGEDUP = "chargedup"
    CHARMED = "charmed"
    CONFUSED = "confused"
    ELEMENTALSHIELD = "elementalshield"
    ELIMINATED = "eliminated"
    ENRAGED = "enraged"
    FAINT = "faint"
    FEEDBACK = "feedback"
    FESTERING = "festering"
    FLINCHING = "flinching"
    HARPOONED = "harpooned"
    LIFEGIFT = "lifegift"
    LIFELEECH = "lifeleech"
    LOCKDOWN = "lockdown"
    NODDINGOFF = "noddingoff"
    PRICKLY = "prickly"
    RETALIATE = "retaliate"
    REVENGE = "revenge"
    SLOW = "slow"
    SPIKY = "spiky"
    WASTING = "wasting"
    WILD = "wild"
