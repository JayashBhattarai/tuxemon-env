"""Data, messages and events supplied to upstream handlers without a game UI.

The active session is context-local. It is set only while resolving a battle,
so independent battles do not share event buses, clocks or trainer variables.
"""

from contextvars import ContextVar
from dataclasses import fields
from functools import lru_cache
import json
import operator
from pathlib import Path
from types import SimpleNamespace

RAW = Path(__file__).resolve().parents[1] / "data/raw"
ACTIVE_SESSION = ContextVar("tuxemon_headless_session")
COEFF_DAMAGE = 7
RECHARGE_RANGE = (0, 5)


@lru_cache(maxsize=None)
def catalogue(filename):
    return json.loads((RAW / filename).read_text(encoding="utf-8"))


def namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: namespace(v) for k, v in value.items()})
    return value


rules = catalogue("rules.json")
config_combat = namespace(rules["combat"])
range_map = {
    key: SimpleNamespace(
        user_stat=SimpleNamespace(stat=rows[0]["user_stat"], weight=rows[0]["weight"]),
        target_stat=SimpleNamespace(stat=rows[1]["target_stat"], weight=rows[1]["weight"]),
    )
    for key, rows in rules["range_map"].items()
}
ELEMENTS = {
    p.stem: json.loads(p.read_text(encoding="utf-8"))
    for p in sorted((RAW.parents[1] / "element").glob("*.json"))
}
db = SimpleNamespace(database={"element": ELEMENTS})
plague_defaults = dict(
    carrier_spreadness=None,
    natural_recovery_chance=0.0,
    symptom_onset_chance=0.0,
    type_weights={},
    shape_weights={},
    status_weights={},
    resistance_modifiers={},
    weight_range=None,
    height_range=None,
    inoculation=None,
    cure=None,
    message_spread_success=None,
    message_target_resists=None,
    message_minor_effect=None,
    message_target_infected=None,
    message_user_suppressed=None,
    message_symptom_onset=None,
)
config_plagues = {
    key: SimpleNamespace(**dict(plague_defaults, **value))
    for key, value in json.loads(
        (Path(__file__).parent / "upstream/plagues.json").read_text(encoding="utf-8")
    )["plagues"].items()
}


class T:
    """Keep translation keys and arguments as inspectable headless messages."""

    @staticmethod
    def translate(key):
        return key

    @staticmethod
    def format(key, params):
        return f"{key}: " + ", ".join(f"{k}={v}" for k, v in params.items())


class CurrencyFormatter:
    def format(self, amount):
        return str(amount)


class Variables(dict):
    def set(self, key, value):
        self[key] = value


def get_event_bus():
    return ACTIVE_SESSION.get().client.event_bus


def set_var(session, key, value):
    session.player.game_variables[key] = value


ops_dict = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "//": operator.floordiv,
    "%": operator.mod,
    "**": operator.pow,
    "=": lambda a, b: b,
}
comparison_ops = {
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    "<": operator.lt,
    ">=": operator.ge,
    "<=": operator.le,
}


comparison_ops.update(
    {
        "less_than": operator.lt,
        "less_or_equal": operator.le,
        "greater_than": operator.gt,
        "greater_or_equal": operator.ge,
        "equals": operator.eq,
        "not_equals": operator.ne,
    }
)


def compare(operation, left, right):
    return comparison_ops[operation](left, right)


def cast_dataclass_parameters(instance):
    """The catalogue's effect parameters are exclusively str/int/float."""
    for field in fields(instance):
        converter = {"str": str, "int": int, "float": float, "bool": bool}.get(field.type)
        if converter:
            setattr(instance, field.name, converter(getattr(instance, field.name)))


class Element:
    def __init__(self, slug):
        if slug not in ELEMENTS:
            raise ValueError(f"Unknown element: {slug}")
        self.slug = slug

    def lookup_multiplier(self, other):
        return next(
            row["multiplier"] for row in ELEMENTS[self.slug]["types"] if row["against"] == other
        )


class ElementTypesHandler:
    @classmethod
    def calculate_affinity_score(cls, attack_types, target_types):
        result = 1.0
        for attack in attack_types:
            for target in target_types:
                result *= attack.lookup_multiplier(target.slug)
        return result


class TypeView:
    def __init__(self, model, attribute):
        self.model, self.attribute = model, attribute
        if not hasattr(model, "default_elements"):
            model.default_elements = list(getattr(model, attribute))

    @property
    def current(self):
        return [Element(slug) for slug in getattr(self.model, self.attribute)]

    def get_type_slugs(self):
        return list(getattr(self.model, self.attribute))

    def has_type(self, slug):
        return slug in self.get_type_slugs()

    def set_types(self, slugs):
        for slug in slugs:
            Element(slug)
        setattr(self.model, self.attribute, list(slugs))
        if self.attribute == "elements":
            self.model.element = slugs[0] if slugs else ""

    def reset_to_default(self):
        self.set_types(self.model.default_elements)


class Session:
    pass
