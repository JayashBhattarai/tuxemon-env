# strategies/player/__init__.py
from functools import partial
from .tactical_player import TacticalPlayer, LimitedSetupPlayer
from .base_player import BasePlayerStrategy
from .random_player import RandomPlayerStrategy
from .max_damage_player import MaxDamagePlayerStrategy
from .type_effective_player import TypeEffectivenessPlayerStrategy
from .frequent_switch_player import FrequentSwitcherStrategy
from .type_switch_player import TypeAdvantageSwitcherStrategy
from .setup_player import SetupMovePlayerStrategy
from .benchmark_players import MaxBasePowerPlayer, DamageGruntPlayer, HealthGymLeaderPlayer


PLAYER_REGISTRY = {
    "random": RandomPlayerStrategy,
    "max_damage": MaxDamagePlayerStrategy,
    "type_effective": TypeEffectivenessPlayerStrategy,
    "frequent_switch": FrequentSwitcherStrategy,
    "type_and_switch": TypeAdvantageSwitcherStrategy,
    "setup": SetupMovePlayerStrategy,
    "accurate-attack": TacticalPlayer,
    "tactical-switch": partial(TacticalPlayer, switch=True),
    "setup-once": LimitedSetupPlayer,
    "max-base-power": MaxBasePowerPlayer,
    "damage-grunt": DamageGruntPlayer,
    "hp-gym-leader": HealthGymLeaderPlayer,
}

# Frozen evaluation panel. The opponent-model training labels are maintained separately.
RESEARCH_OPPONENTS_V1 = (
    "random",
    "max-base-power",
    "damage-grunt",
    "hp-gym-leader",
    "type_and_switch",
)


def get_player_strategy(name: str, team, opponent) -> BasePlayerStrategy:
    strategy_class = PLAYER_REGISTRY.get(name.lower())
    if not strategy_class:
        raise ValueError(f"Unknown player strategy: {name}")

    return strategy_class(team, opponent)
