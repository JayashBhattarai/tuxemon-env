"""Reproducible individual stats from upstream shape and taste definitions."""

STAT_NAMES = ("hp", "melee", "ranged", "armour", "dodge", "speed")
LEVEL_COEFFICIENT = 7


def calculate_stats(
    shape_stats,
    level=50,
    *,
    ivs=None,
    training_points=None,
    custom_stats=None,
    taste_cold=None,
    taste_warm=None,
    tastes=None,
    coefficient=LEVEL_COEFFICIENT,
):
    """Apply current Tuxemon arithmetic, including cold-then-warm rounding.

    Defaults are a controlled neutral research preset, not random wild-monster
    generation. Evolution stage is intentionally absent from the formula.
    """
    if not isinstance(level, int) or not 1 <= level <= 100:
        raise ValueError("Level must be an integer from 1 to 100")
    ivs, training_points, custom_stats = ivs or {}, training_points or {}, custom_stats or {}
    for name in STAT_NAMES:
        if not isinstance(ivs.get(name, 0), int) or not 0 <= ivs.get(name, 0) <= 15:
            raise ValueError("Upstream IVs must be integers from 0 to 15")
        if (
            not isinstance(training_points.get(name, 0), int)
            or not 0 <= training_points.get(name, 0) <= 150
        ):
            raise ValueError("Training points must be integers from 0 to 150 per stat")
    if sum(training_points.values()) > 300:
        raise ValueError("Training points exceed the 300-point total cap")
    selected_tastes = []
    for slug, kind in ((taste_cold, "cold"), (taste_warm, "warm")):
        if slug is not None:
            if not tastes or slug not in tastes or tastes[slug]["taste_type"] != kind:
                raise ValueError(f"Unknown or inappropriate {kind} taste: {slug}")
            selected_tastes.append(tastes[slug])
    stats = {}
    for name in STAT_NAMES:
        value = int(
            shape_stats[name] * (level + coefficient)
            + ivs.get(name, 0)
            + int(training_points.get(name, 0) * (level / 100))
            + custom_stats.get(name, 0)
        )
        for taste in selected_tastes:
            multiplier = 1.0
            for modifier in taste["modifiers"]:
                if name in modifier["values"]:
                    multiplier *= modifier["multiplier"]
            value = round(value * multiplier)
        stats[name] = value
    return stats
