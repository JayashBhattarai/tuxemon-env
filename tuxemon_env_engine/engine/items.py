"""Battle-scope item host based on pinned official item/effect code.

SPDX-License-Identifier: GPL-3.0
Upstream: Copyright (c) 2014-2026 William Edwards, Benjamin Bean.
Capture, progression and overworld effects deliberately remain unavailable.
"""

from dataclasses import dataclass
from uuid import uuid4
import random
from .adapters import Item, Monster, Status, conditions_pass
from .context import catalogue
from .schema import StatModel
from .upstream.stat_utils import apply_stat_modifiers, get_source_key
from .upstream.core_effect import ItemEffectResult


def records():
    return {row["slug"]: row for row in catalogue("items.json")["items"]}


@dataclass(frozen=True)
class ItemChoice:
    slug: str
    target: int


class BattleItem(Item):
    def __init__(self, slug, quantity=1):
        self.data = records()[slug]
        self.slug = self.name = slug
        self.instance_id = uuid4()
        self.quantity = quantity
        self.sort = self.data.get("sort", "utility")
        self.stat_modifiers = {
            key: StatModel(**value) for key, value in self.data.get("stat_modifiers", {}).items()
        }
        supported = {"heal", "restore", "statchange", "switch_type", "die", "buff"}
        if any(effect["type"] not in supported for effect in self.data.get("effects", [])):
            raise ValueError("Item is outside the battle-only format: " + slug)

    def is_immune(self, status):
        immunities = self.data.get("immunity_to_status", [])
        return status in immunities or "all" in immunities

    def can_use(self, target):
        if self.quantity <= 0 or "MainCombatMenuState" not in self.data.get("usable_in", []):
            return False
        for condition in self.data.get("conditions", []):
            kind = condition["type"]
            if kind == "has_status":
                passed = target.status.status_exists()
            elif kind == "base" and condition["parameters"][0] == "types":
                passed = target.has_type(condition["parameters"][1])
            elif kind in ("status", "current_hp"):
                if not conditions_pass([condition], target):
                    return False
                continue
            else:
                raise ValueError("Unsupported item condition: " + kind)
            if passed != (condition.get("operator", "is") == "is"):
                return False
        return True

    def use(self, session, user, target, held=False):
        success = False
        for effect in self.data.get("effects", []):
            kind, params = effect["type"], effect.get("parameters", [])
            applied = True
            if kind == "heal":
                if target.status.has_status("festering") and self.data.get("category") == "potion":
                    applied = False
                else:
                    amount = (
                        int(params[0])
                        if params[1] == "fixed"
                        else int(target.hp * float(params[0]))
                    )
                    target.current_hp = max(0, min(target.hp, target.current_hp + amount))
            elif kind == "restore":
                target.status.clear_status(session)
            elif kind == "statchange":
                apply_stat_modifiers(target, self, self.stat_modifiers)
            elif kind == "switch_type":
                target.types.set_types([params[0]])
            elif kind == "die":
                if session.client.combat_session.turn == 1:
                    target.status.apply_status(
                        session, Status.create(random.choice(params[0].split(":")), target)
                    )
            elif kind == "buff":
                value = int(getattr(target, params[0], 0) * float(params[1]))
                target.temporary_stat_boosts.add_flat(get_source_key(self), params[0], value)
            success = success or applied
        # Pinned default consumes inventory items even when their effects fail.
        if not held and self.data.get("behaviors", {}).get("consumable", True):
            self.quantity -= 1
        target.model.update_state()
        return ItemEffectResult(name=self.name, success=success)


def item_actions(team):
    if not getattr(team, "items_enabled", False):
        return []
    active = team.active_monster
    if active is None or active.out_of_range or active.is_charging or active.locked_turns_left:
        return []
    return [
        ItemChoice(slug, index)
        for slug, item in team.inventory.items()
        for index, monster in enumerate(team.monsters)
        if item.can_use(Monster(monster))
    ]


def configure_items(team, enabled=False, held_policy="none", inventory=None):
    team.items_enabled = enabled
    team.inventory = {}
    if not enabled:
        if held_policy != "none" or inventory:
            raise ValueError("Enable items before assigning equipment or inventory")
        return
    for slug, quantity in (
        inventory if inventory is not None else {"potion": 1, "restoration": 1}
    ).items():
        if type(quantity) is not int or quantity < 0:
            raise ValueError("Item quantities must be nonnegative integers")
        item = BattleItem(slug, quantity)
        if "MainCombatMenuState" not in item.data.get("usable_in", []):
            raise ValueError("Not a trainer battle item: " + slug)
        team.inventory[slug] = item
    if held_policy not in ("none", "random", "curated"):
        raise ValueError("Unknown held-item policy")
    pool = ["antidote_grapes", "feather", "flute", "marble", "refreshing_slice", "toy_bear"]
    for monster in team.monsters:
        if held_policy == "random":
            monster.held_item = BattleItem(random.choice(pool))
        elif held_policy == "curated":
            # Local reproducible role heuristic, NOT an official recommendation.
            slug = "feather" if monster.speed >= monster.armour else "antidote_grapes"
            monster.held_item = BattleItem(slug)


def equip(monster, slug):
    item = BattleItem(slug)
    if not item.data.get("behaviors", {}).get("holdable", False):
        raise ValueError("Item cannot be held: " + slug)
    monster.held_item = item
