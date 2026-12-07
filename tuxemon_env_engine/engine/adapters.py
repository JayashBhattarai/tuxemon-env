"""Translate the existing research models into the official handler API.

Adapters reference model objects, never a battle or global client. Team copies
used by search policies therefore retain independent cooldown and status state.
"""

from functools import lru_cache
import importlib
from pathlib import Path
import json
from types import SimpleNamespace
from uuid import uuid4

from .context import TypeView, catalogue, compare
from .schema import EffectPhase, Modifier, SpeedLabel, StatModel, TargetType
from .upstream.core_processor import EffectProcessor
from .upstream.lifecycle import Lifecycle
from .upstream.modifiers import ModifiersHandler
from .upstream.stats import BasicStats, TemporaryStatBoosts


@lru_cache(maxsize=None)
def effect_class(name):
    manifest = json.loads((Path(__file__).parent / "upstream/manifest.json").read_text())
    if name not in manifest["effects"]:
        raise ValueError(f"Effect is not in the pinned engine: {name}")
    module = importlib.import_module(f"tuxemon_env_engine.engine.upstream.effects.{name}")
    return getattr(module, manifest["effects"][name])


def processor(definitions):
    return EffectProcessor(
        [effect_class(row["type"])(*row.get("parameters", [])) for row in definitions]
    )


def conditions_pass(definitions, target):
    for row in definitions:
        params = row.get("parameters", [])
        if row["type"] == "status":
            actual = target.status.has_status(params[0])
        elif row["type"] == "current_hp":
            actual = compare(params[0], target.hp_ratio, float(params[1]))
        else:
            raise ValueError(f"Unknown condition: {row['type']}")
        if actual != (row.get("operator", "is") == "is"):
            return False
    return True


class TechniqueStats:
    def __init__(self, model):
        object.__setattr__(self, "model", model)

    def __getattr__(self, name):
        value = getattr(object.__getattribute__(self, "model"), name)
        return value / 100 if name == "accuracy" else value

    def __setattr__(self, name, value):
        setattr(self.model, name, value * 100 if name == "accuracy" else value)


class Technique:
    def __init__(self, model):
        self.model = model
        self.stats = TechniqueStats(model)
        self.types = TypeView(model, "elements")
        self.stat_modifiers = {
            name: StatModel(**row)
            for name, row in model.source_data.get("stat_modifiers", {}).items()
        }

    @classmethod
    def create(cls, slug):
        from tuxemon_env_engine.utils.sample_data import create_move_from_data

        records = catalogue("techniques.json")["techniques"]
        record = next((row for row in records if row["slug"] == slug), None)
        if record is None:
            raise ValueError(f"Unknown technique: {slug}")
        return cls(create_move_from_data(record))

    def __getattr__(self, name):
        model = object.__getattribute__(self, "model")
        if name == "target":
            return model.target or {
                key.value: key == TargetType.ENEMY_MONSTER for key in TargetType
            }
        if name in ("power", "accuracy", "potency", "healing_power"):
            return getattr(self.stats, name)
        if name == "speed":
            return SpeedLabel(self.model.speed).numeric_value
        if name == "range":
            return self.model.move_type
        return getattr(model, name)

    def __setattr__(self, name, value):
        if name in ("power", "accuracy", "potency", "healing_power"):
            setattr(self.stats, name, value)
        elif name in ("hit", "use_tech"):
            setattr(self.model, name, value)
        else:
            object.__setattr__(self, name, value)

    @property
    def default_stats(self):
        return SimpleNamespace(**self.model.default_stats)

    @property
    def is_recharging(self):
        return self.cooldown.is_recharging

    def reset_current_stats(self):
        for name, value in self.model.default_stats.items():
            setattr(self.stats, name, value)

    def has_effect(self, name):
        return any(row["type"] == name for row in self.effects)

    def has_effect_param(self, name, value):
        return any(
            row["type"] == name and value in row.get("parameters", []) for row in self.effects
        )

    def has_type(self, slug):
        return self.types.has_type(slug)

    def validate_monster(self, session, target):
        return conditions_pass(self.model.source_data.get("conditions", []), target)

    def can_use(self, session, target):
        return (
            self.model.runtime_supported
            and not self.is_recharging
            and self.validate_monster(session, target)
        )

    def use(self, session, user, target):
        self.model.attempts += 1
        definitions = self.effects
        if not definitions and not self.model.source_data:
            definitions = [{"type": "damage"}]
        result = processor(definitions).process_tech(session, self, user, target)
        self.cooldown.trigger()
        if result.success:
            self.model.successes += 1
        else:
            self.model.failures += 1
        return result


class MoveView:
    def __init__(self, model):
        self.model = model

    def get_moves(self):
        return [Technique(move) for move in self.model.moves]

    def reset_current_stats(self):
        for move in self.get_moves():
            move.reset_current_stats()

    def recharge_moves(self):
        for move in self.model.moves:
            move.cooldown.tick()


class Monster:
    def __new__(cls, model=None):
        # Upstream queues compare actors/targets with `is`, not just equality.
        # One canonical wrapper per model preserves that contract through swaps.
        if model is None:
            return object.__new__(cls)
        if getattr(model, "engine_adapter", None) is None:
            model.engine_adapter = object.__new__(cls)
        return model.engine_adapter

    def __init__(self, model):
        self.model = model
        self.types = TypeView(model, "element")
        self.moves = MoveView(model)

    def __hash__(self):
        return id(self.model)

    def __eq__(self, other):
        return isinstance(other, Monster) and self.model is other.model

    def __getattr__(self, name):
        model = object.__getattribute__(self, "model")
        if name == "hp":
            return self.model.max_hp
        if name == "shape":
            shape = self.model.source_data.get("shape", "hunter")
            return SimpleNamespace(
                slug=shape,
                attributes=BasicStats.from_dict(catalogue("rules.json")["shapes"][shape]),
            )
        if name in ("weight", "height", "tags", "terrains", "stage", "species"):
            return self.model.source_data.get(name, 0 if name in ("weight", "height") else [])
        if name == "held_item":
            return model.held_item if getattr(model.owner, 'items_enabled', False) else None
        return getattr(model, name)

    @property
    def current_hp(self):
        return self.model.hp

    @current_hp.setter
    def current_hp(self, value):
        self.model.hp = value
        self.model.update_state()

    @property
    def hp_ratio(self):
        return min(self.current_hp / self.hp if self.hp else 0, 1)

    @property
    def missing_hp(self):
        return max(min(self.hp - self.current_hp, self.hp), 0)

    @property
    def is_fainted(self):
        return self.current_hp <= 0

    @property
    def out_of_range(self):
        return self.model.out_of_range

    @out_of_range.setter
    def out_of_range(self, value):
        self.model.out_of_range = value

    @property
    def is_confused(self):
        return self.model.is_confused

    @is_confused.setter
    def is_confused(self, value):
        self.model.is_confused = value

    @property
    def is_charging(self):
        return self.model.is_charging

    @is_charging.setter
    def is_charging(self, value):
        self.model.is_charging = value

    @property
    def locked_turns_left(self):
        return self.model.locked_turns_left

    @locked_turns_left.setter
    def locked_turns_left(self, value):
        self.model.locked_turns_left = value

    @property
    def base_stats(self):
        return BasicStats(
            **{
                name: self.hp if name == "hp" else getattr(self.model, name)
                for name in BasicStats.names()
            }
        )

    @property
    def temporary_stat_boosts(self):
        if self.model.temporary_stat_boosts is None:
            self.model.temporary_stat_boosts = TemporaryStatBoosts()
        return self.model.temporary_stat_boosts

    @property
    def status(self):
        from .upstream.status_handler import MonsterStatusHandler

        if self.model.status_handler is None:
            self.model.status_handler = MonsterStatusHandler()
        return self.model.status_handler

    @property
    def plague(self):
        from .upstream.plague import MonsterPlagueHandler

        if self.model.plague_handler is None:
            self.model.plague_handler = MonsterPlagueHandler()
        return self.model.plague_handler

    def get_combat_stats(self):
        base = self.base_stats
        return base + self.temporary_stat_boosts.total(base)

    def get_owner(self):
        if self.model.owner is None:
            raise ValueError("Monster has no team")
        return NPC(self.model.owner)

    def has_type(self, slug):
        return self.types.has_type(slug)

    def sync_status(self):
        from tuxemon_env_engine.models.enums import StatusCondition

        current = self.status.current_status
        self.model.status = StatusCondition(current.slug) if current else StatusCondition.NONE


class Status:
    def __init__(self, slug, host, steps=0):
        definition = next(row for row in catalogue("rules.json")["statuses"] if row["slug"] == slug)
        self.data = definition
        self.slug, self.host, self.steps = slug, host, steps
        self.name = slug
        self.instance_id = uuid4()
        self.lifecycle = Lifecycle(definition.get("duration", 0), definition.get("max_stacks", 5))
        self.phase = EffectPhase.DEFAULT
        self.linked_monster = None
        self._effect_applied = set()
        self.stat_modifiers = {
            key: StatModel(**row) for key, row in definition.get("stat_modifiers", {}).items()
        }
        self.modifiers = ModifiersHandler(
            [Modifier(**row) for row in definition.get("modifiers", [])]
        )
        self.use_failure = definition.get("use_failure")

    @classmethod
    def create(cls, slug, host, steps=0):
        return cls(slug, host, steps)

    def __getattr__(self, name):
        data = object.__getattribute__(self, "data")
        defaults = {"bond": False, "sort": "meta", "category": None}
        if name in data or name in defaults or name.startswith("on_"):
            return data.get(name, defaults.get(name))
        raise AttributeError(name)

    @property
    def nr_turn(self):
        return self.lifecycle.turn

    def tick_turn(self):
        self.lifecycle.tick_turn()

    def stack(self):
        self.lifecycle.stack()

    def advance_round(self):
        self.lifecycle.advance_use()

    def is_use_expired(self, max_uses=1):
        return self.lifecycle.is_use_expired(max_uses)

    def has_exceeded_duration(self):
        return self.lifecycle.has_exceeded_duration()

    def has_phase(self, phase):
        return self.phase == phase

    def is_already_applied(self, name):
        return name in self._effect_applied

    def mark_applied(self, name):
        self._effect_applied.add(name)

    def set_linked_monster(self, monster):
        self.linked_monster = monster

    def validate_monster(self, session, monster):
        return conditions_pass(self.data.get("conditions", []), monster)

    def use(self, session, phase):
        self.phase = phase
        return processor(self.data["effects"]).process_status(session, self)


class NPC:
    def __init__(self, team):
        self.team = team

    def __hash__(self):
        return id(self.team)

    def __eq__(self, other):
        return isinstance(other, NPC) and self.team is other.team

    @property
    def monsters(self):
        return [Monster(monster) for monster in self.team.monsters]

    @property
    def party(self):
        return SimpleNamespace(
            is_fainted=self.team.is_defeated(), alive=[m for m in self.monsters if not m.is_fainted]
        )

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "team"), name)


def decode_status(records, monster):
    return [Status.create(row["slug"], monster, row.get("steps", 0)) for row in records or []]


def encode_status(statuses):
    return [{"slug": status.slug, "steps": status.steps} for status in statuses]


class Item:
    """Type marker shared by the queue and optional battle-item host."""
