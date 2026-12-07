"""Upstream base damage equation with the pinned official type data.

The upstream base formula has no STAB, random damage roll or critical hit.
See docs/MECHANICS_AUDIT.md for the limits of the supported ruleset.
"""

from tuxemon_env_engine.core.type_chart import TypeChart


class DamageCalculator:
    RANGE_STATS = {
        "melee": ("melee", "armour"),
        "ranged": ("ranged", "dodge"),
        "touch": ("melee", "dodge"),
        "reach": ("ranged", "armour"),
    }

    @classmethod
    def raw_damage(cls, attacker, defender, move):
        if move.power <= 0 or move.move_type == "special":
            return 0.0
        if move.move_type == "reliable":
            ratio = 1.0
        else:
            attack_stat, defense_stat = cls.RANGE_STATS[move.move_type]
            ratio = attacker.get_effective_stat(attack_stat) / max(
                1, defender.get_effective_stat(defense_stat)
            )
        return ratio * (7 + attacker.level) * move.power

    @classmethod
    def calculate(cls, attacker, defender, move, deterministic=False):
        """Return damage on hit and effectiveness; retain the old call signature."""
        if not move.runtime_supported:
            raise ValueError(f"Unsupported technique effects: {move.name}: {move.runtime_issues}")
        from tuxemon_env_engine.engine.adapters import Monster, Technique
        from tuxemon_env_engine.engine.upstream.formula import simple_damage_calculate
        if move.move_type == "special":
            return 0, TypeChart().get_move_multiplier(move, defender)
        return simple_damage_calculate(Technique(move), Monster(attacker), Monster(defender))

    @classmethod
    def expected_damage(cls, attacker, defender, move):
        """Mean direct damage including the chance to miss."""
        damage, _ = cls.calculate(attacker, defender, move)
        return damage * move.accuracy / 100

    @classmethod
    def can_ko(cls, attacker, defender, move):
        """Return whether a direct hit can KO, and its accuracy-based probability."""
        damage, _ = cls.calculate(attacker, defender, move)
        can_ko = defender.hp > 0 and damage >= defender.hp and move.accuracy > 0
        return can_ko, move.accuracy / 100 if can_ko else 0.0
