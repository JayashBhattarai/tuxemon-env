"""Small data-only schema used by the headless upstream code."""

from dataclasses import dataclass
from .upstream.enums import (
    EffectPhase as EffectPhase,
    Range as Range,
    SpeedLabel as SpeedLabel,
    CategoryStatus as CategoryStatus,
    ResponseStatus as ResponseStatus,
    BlockedReason as BlockedReason,
    TargetType as TargetType,
    PlagueType as PlagueType,
    StackingMode as StackingMode,
    Comparison as Comparison,
)


@dataclass
class StatModel:
    value: float = 0.0
    step: int = None
    max_deviation: int = 0
    operation: str = "+"
    overridetofull: bool = False
    max_step_limit: float = 6.0
    scaling_mode: str = "nonlinear"


@dataclass
class Modifier:
    attribute: str
    values: tuple = ()
    multiplier: float = 1.0
    priority: int = 0
    stacking: str = "multiplicative"
    max_stacks: int = None
    condition_name: str = None
    source: str = None
    turns_remaining: int = None
