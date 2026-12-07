# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
# Adapted for headless battles; see manifest.json and README.md.
from __future__ import annotations
import logging, math, random
from collections.abc import Sequence
from typing import TYPE_CHECKING
from tuxemon_env_engine.engine.context import config_combat, range_map, COEFF_DAMAGE
if TYPE_CHECKING:
    from tuxemon_env_engine.engine.adapters import Monster, Technique
    from tuxemon_env_engine.engine.context import Element
logger = logging.getLogger(__name__)
def simple_damage_multiplier(
    attack_types: Sequence[Element],
    target_types: Sequence[Element],
    additional_factors: dict[str, float] | None = None,
) -> float:
    """
    Calculates damage multiplier based on strengths and weaknesses.

    Parameters:
        attack_types: The types of the technique.
        target_types: The types of the target.
        additional_factors: A dictionary of additional factors to apply to
        the damage multiplier (default None)

    Returns:
        The attack multiplier.
    """
    from tuxemon_env_engine.engine.context import ElementTypesHandler

    multiplier = ElementTypesHandler.calculate_affinity_score(
        attack_types, target_types
    )
    min_range, max_range = config_combat.multiplier_range
    multiplier = min(max_range, max(min_range, multiplier))

    if additional_factors:
        multiplier *= math.prod(additional_factors.values())

    return multiplier


def simple_damage_calculate(
    technique: Technique,
    user: Monster,
    target: Monster,
    additional_factors: dict[str, float] | None = None,
) -> tuple[int, float]:
    """
    Calculates the damage of a technique based on stats and multiplier.

    Parameters:
        technique: The technique to calculate for.
        user: The user of the technique.
        target: The one the technique is being used on.
        additional_factors: A dictionary of additional factors to apply to
        the damage multiplier (default None)

    Returns:
        A tuple (damage, multiplier).
    """

    if technique.range not in range_map:
        logger.error(
            f"Unhandled damage category for technique '{technique.name}': {technique.range}"
        )
        return 0, 0.0

    range_map_entry = range_map[technique.range]

    user_combat_stats = user.get_combat_stats()
    target_combat_stats = target.get_combat_stats()

    logger.debug(
        f"--- Damage calculation: {user.name} uses {technique.name} on {target.name} ---"
    )

    user_strength: float = 0
    user_stat = range_map_entry.user_stat
    if user_stat.stat == "level":
        raw_user_stat = user.level
        user_strength += (COEFF_DAMAGE + user.level) * user_stat.weight
    else:
        raw_user_stat = getattr(user_combat_stats, user_stat.stat, 0)
        user_strength += (
            raw_user_stat * (COEFF_DAMAGE + user.level) * user_stat.weight
        )
    logger.debug(
        f"  User: {user.name} Lv{user.level} | {user_stat.stat}={raw_user_stat} "
        f"| user_strength = ({COEFF_DAMAGE}+{user.level}) * {raw_user_stat} * {user_stat.weight} = {user_strength}"
    )

    target_resist: float = 0
    target_stat = range_map_entry.target_stat
    if target_stat.stat == "resist":
        raw_target_stat = 1
        target_resist += 1 * target_stat.weight
    else:
        raw_target_stat = getattr(target_combat_stats, target_stat.stat, 0)
        target_resist += raw_target_stat * target_stat.weight
    logger.debug(
        f"  Target: {target.name} | {target_stat.stat}={raw_target_stat} "
        f"| target_resist = {raw_target_stat} * {target_stat.weight} = {target_resist}"
    )

    target_resist = max(1, target_resist)
    logger.debug(f"  target_resist (floor 1): {target_resist}")

    mult = simple_damage_multiplier(
        (technique.types.current), (target.types.current), additional_factors
    )
    logger.debug(
        f"  Types: {[t.slug for t in technique.types.current]} vs "
        f"{[t.slug for t in target.types.current]} | multiplier={mult}"
    )

    move_strength = technique.power * mult
    logger.debug(
        f"  move_strength = power({technique.power}) * mult({mult}) = {move_strength}"
    )

    damage = int(user_strength * move_strength / target_resist)
    logger.debug(
        f"  damage = int({user_strength} * {move_strength} / {target_resist}) = {damage}"
    )

    user_statuses = [s.slug for s in user.status.get_statuses()]
    target_statuses = [s.slug for s in target.status.get_statuses()]

    status_part = ""
    if user_statuses:
        status_part += f" user_status={user_statuses}"
    if target_statuses:
        status_part += f" target_status={target_statuses}"

    logger.info(
        f"[COMBAT] {user.name} Lv{user.level} -[{technique.name}]-> {target.name} | "
        f"range={technique.range} power={technique.power} mult={mult:.2f} "
        f"user_str={user_strength:.1f} target_res={target_resist:.1f}"
        f"{status_part} => {damage} dmg"
    )
    return damage, mult


def simple_heal(
    technique: Technique,
    monster: Monster,
    additional_factors: dict[str, float] | None = None,
) -> int:
    """
    Calculates the simple healing amount based on the technique's healing
    power and the monster's level.

    Parameters:
        technique: The technique being used.
        monster: The monster being healed.
        additional_factors: A dictionary of additional factors to apply to
        the healing amount (default None)

    Returns:
        int: The calculated healing amount.
    """
    base_heal = COEFF_DAMAGE + monster.level * technique.healing_power
    if additional_factors:
        factor_multiplier = math.prod(additional_factors.values())
        base_heal = base_heal * factor_multiplier
    return int(base_heal)


def calculate_time_based_multiplier(
    hour: int,
    peak_hour: int,
    max_multiplier: float,
    start: int,
    end: int,
) -> float:
    """
    Calculate the multiplier based on the given hour and peak hour.

    Parameters:
        hour: The current hour.
        peak_hour: The peak hour.
        max_multiplier: The maximum power.
        start: The start hour of the period.
        end: The end hour of the period.

    Returns:
        float: The calculated multiplier.
    """
    if end < start:
        end += 24
    if hour < start:
        hour += 24
    if peak_hour < start:
        peak_hour += 24
    if end > 47 or hour > 47 or peak_hour > 47:
        return 0.0

    if start <= hour < end:
        distance_from_peak = abs(hour - peak_hour)
        if distance_from_peak > (end - start) / 2:
            distance_from_peak = (end - start) - distance_from_peak
        weighted_power = max_multiplier * (
            1 - (distance_from_peak / ((end - start) / 2)) ** 2
        )
        return max(weighted_power, 0.0)
    else:
        return 0.0


def simple_recover(target: Monster, divisor: int) -> int:
    """
    Simple recover based on target's full hp.

    Parameters:
        target: The one being healed.
        divisor: The number by which target HP is to be divided.

    Returns:
        Recovered health.
    """
    heal = min(target.hp // divisor, target.missing_hp)
    return heal


def calculate_hp_transfer(user: Monster, target: Monster, divisor: int) -> int:
    """
    Calculates the amount of HP transferred from one monster to another.

    Parameters:
        user: The monster receiving HP.
        target: The monster donating HP.
        divisor: Scaling factor based on target's max HP.

    Returns:
        The amount of HP to be transferred, capped by target's current HP
        and user's missing HP.
    """
    heal = min(target.hp // divisor, target.current_hp, user.missing_hp)
    return heal


def relative_escape(user: Monster, target: Monster) -> bool:
    monster_strength = (target.melee + target.ranged + target.dodge) / 3
    level_advantage = user.level - target.level
    escape_chance = (
        0.2
        + (0.1 * level_advantage)
        - (0.05 * monster_strength / 10)
        + (0.05 * user.speed / 10)
    )
    escape_chance = max(0, min(escape_chance, 1))
    return random.random() <= escape_chance


def default_escape(user: Monster, target: Monster, attempts: int) -> bool:
    escape_chance = 0.4 + (0.15 * (attempts + user.level - target.level))
    return random.random() <= escape_chance


def attempt_escape(
    method: str, user: Monster, target: Monster, attempts: int
) -> bool:
    """
    Attempt to escape from a target monster.

    Parameters:
        method: The escape method to use.
        user: The monster attempting to escape.
        target: The monster from which the user is attempting to escape.
        attempts: The number of attempts the user has made to escape so far.

    Returns:
        True if the escape is successful, False otherwise.

    Raises:
        ValueError: If the specified method is not supported.
    """
    if method == "default":
        return default_escape(user, target, attempts)
    elif method == "relative":
        return relative_escape(user, target)
    elif method == "always":
        return True
    elif method == "never":
        return False
    else:
        raise ValueError(f"A formula for {method} doesn't exist.")


def speed_monster(monster: Monster, technique: Technique) -> int:
    """
    Calculate the speed modifier for the given monster / technique.
    """
    min_mod = max(config_combat.min_speed_modifier, 1)
    combat_stats = monster.get_combat_stats()
    base_speed = float(max(combat_stats.speed, 0))

    # Calculate modifier based on technique speed
    speed_adjustment = technique.speed * config_combat.speed_factor
    speed_bonus = config_combat.base_speed_bonus + speed_adjustment

    # Base calculation
    speed_modifier = base_speed * speed_bonus

    # Ensure minimum bound
    speed_modifier = max(speed_modifier, min_mod)

    # Use dodge as a strategic tiebreaker
    speed_modifier += (
        max(float(combat_stats.dodge), 0) * config_combat.dodge_modifier
    )

    return int(speed_modifier)

