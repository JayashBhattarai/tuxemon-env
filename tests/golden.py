"""Differential replay against a real pinned Tuxemon checkout (Python >=3.10)."""

import argparse
import hashlib
import json
import logging
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REVISION = "9e6258ff726b786040a267e8bdbbf037b560285e"


class LocalBattle:
    def __init__(self, fixture):
        from tuxemon_env_engine.utils.sample_data import (
            create_monster_from_data,
            create_move_pool,
            create_move_from_data,
        )
        from tuxemon_env_engine.engine.context import catalogue
        from tuxemon_env_engine.engine.adapters import Monster
        from tuxemon_env_engine.models.team import Team
        from tuxemon_env_engine.models.level_profile import at_level
        from tuxemon_env_engine.engine.items import configure_items, equip

        records = {r["slug"]: r for r in catalogue("tuxemon_data.json")["monsters"]}
        pool = create_move_pool(ROOT / "tuxemon_env_engine/data/raw/techniques.json")
        techniques = {r["slug"]: r for r in catalogue("techniques.json")["techniques"]}
        teams = []
        for side, rows in enumerate(fixture["teams"]):
            monsters = []
            for row in rows:
                monster = create_monster_from_data(
                    at_level(records[row["slug"]], fixture.get("level", 50)), pool
                )
                monster.moves = [create_move_from_data(techniques[s]) for s in row["moves"]]
                monster.hp = int(monster.max_hp * row.get("hp_fraction", 1))
                monsters.append(monster)
            teams.append(Team(monsters, f"Team {side}"))
            configure_items(
                teams[-1],
                fixture.get("items_enabled", False),
                inventory=fixture.get("inventory", {}) if fixture.get("items_enabled") else None,
            )
            if fixture.get("items_enabled"):
                for monster, row in zip(monsters, rows):
                    if row.get("held"):
                        equip(monster, row["held"])
        self.teams, self.fixture = teams, fixture
        self.hosts = [Monster(m) for t in teams for m in t.monsters]
        self.order = []
        self.item_result_start = 0

    def prepare(self):
        from tuxemon_env_engine.engine.battle import BattleSimulator

        self.combat = BattleSimulator(
            *self.teams,
            hour=self.fixture.get("hour", 12),
            indoors=self.fixture.get("indoors", False),
            level=self.fixture.get("level", 50),
        )
        self.session = self.combat.session
        original_pop = self.combat.action_queue.pop

        def pop():
            action = original_pop()
            self.order.append(
                [self.index(action.user), action.method.slug, self.index(action.target)]
            )
            return action

        self.combat.action_queue.pop = pop

    def index(self, monster):
        from tuxemon_env_engine.engine.adapters import NPC

        if isinstance(monster, NPC):
            return "trainer" + str(self.teams.index(monster.team))
        return None if monster is None else self.hosts.index(monster)

    def apply_status(self, index, slug, linked=None):
        self.combat.apply_condition(
            self.hosts[index].model, slug, None if linked is None else self.hosts[linked].model
        )

    def step(self, choices):
        self.order = []
        self.item_result_start = len(self.combat.effect_results)
        actions = []
        for team, choice in zip(self.teams, choices):
            if isinstance(choice, dict):
                from tuxemon_env_engine.engine.items import ItemChoice

                actions.append(ItemChoice(choice["item"], choice["target"]))
            elif isinstance(choice, int):
                actions.append(choice)
            elif team.active_monster is None or self.combat.skips_decision(team.active_monster.engine_adapter):
                actions.append(None)
            else:
                actions.append(
                    next(m for m in team.active_monster.available_moves if m.slug == choice)
                )
        self.combat.execute_turn(*actions)

    @property
    def ended(self):
        return self.combat.is_battle_over()

    def monsters(self):
        return self.hosts


def snapshot(battle):
    fixture = getattr(battle, "fixture", {})
    monsters = battle.monsters()
    rows = []
    for monster in monsters:
        statuses = []
        for status in monster.status.get_statuses():
            statuses.append(
                {
                    "slug": status.slug,
                    "lifecycle": dict(vars(status.lifecycle)),
                    "linked": battle.index(status.linked_monster),
                }
            )
        rows.append(
            {
                "slug": monster.slug,
                "hp": monster.current_hp,
                "max_hp": monster.hp,
                "level": monster.level,
                "stats": monster.get_combat_stats().to_dict(),
                "types": [t.slug for t in monster.types.current],
                "statuses": statuses,
                "out_of_range": monster.out_of_range,
                "charging": monster.is_charging,
                "locked": monster.locked_turns_left,
                "confused": monster.is_confused,
                "plagues": monster.plague.encode_plagues(),
                "moves": [
                    {
                        "slug": m.slug,
                        "power": m.power,
                        "accuracy": round(m.accuracy, 12),
                        "potency": m.potency,
                        "healing_power": m.healing_power,
                        "types": [t.slug for t in m.types.current],
                        "cooldown": dict(vars(m.cooldown)),
                        "counts": [m.attempts, m.successes, m.failures],
                    }
                    for m in monster.moves.get_moves()
                ],
            }
        )
        if "items_enabled" in fixture:
            rows[-1]["held"] = monster.held_item.slug if monster.held_item else None
    active = [battle.index(m) for m in battle.combat.active_monsters]
    pending = [
        {
            "due": due,
            "actor": battle.index(a.user),
            "target": battle.index(a.target),
            "move": a.method.slug,
            "power": a.method.power,
        }
        for due, a in battle.combat.action_queue.pending
    ]
    if isinstance(battle, LocalBattle):
        balances = [t.money for t in battle.teams]
    else:
        balances = [p.money_controller.money_manager.get_money() for p in battle.players]
    inventory, legal_items = [], []
    for side in range(2):
        stock, legal = {}, []
        for slug in fixture.get("inventory", {}) if fixture.get("items_enabled") else ():
            if isinstance(battle, LocalBattle):
                item = battle.teams[side].inventory[slug]
                quantity = item.quantity
                valid = item.can_use
            else:
                item = battle.players[side].bag.find_item(slug)
                quantity = item.stock.quantity if item else 0
                valid = lambda target: (
                    item is not None and item.validate_monster(battle.session, target)
                )
            stock[slug] = quantity
            for index, monster in enumerate(monsters[side * 3 : side * 3 + 3]):
                if valid(monster):
                    legal.append([slug, index])
        inventory.append(stock)
        legal_items.append(legal)
    result = {
        "monsters": rows,
        "active": active,
        "pending": pending,
        "ended": battle.ended,
        "money": balances,
        "hit_rolls": [battle.combat.get_tech_hit(m) for m in battle.combat.active_monsters],
        "order": list(battle.order),
    }
    if "items_enabled" in fixture:
        result.update(inventory=inventory, legal_item_targets=legal_items)
        if isinstance(battle, LocalBattle):
            from tuxemon_env_engine.engine.upstream.core_effect import ItemEffectResult

            result["item_results"] = [
                [slug, effect.success]
                for _, slug, effect in battle.combat.effect_results[battle.item_result_start :]
                if isinstance(effect, ItemEffectResult)
            ]
        else:
            result["item_results"] = list(battle.item_results)
    return result


def differences(a, b, path=""):
    if type(a) is not type(b) and not isinstance(a, (int, float)):
        return [{"path": path, "local": a, "official": b}]
    if isinstance(a, dict):
        result = []
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                result.append(
                    {"path": path + "/" + key, "local": a.get(key), "official": b.get(key)}
                )
            else:
                result.extend(differences(a[key], b[key], path + "/" + key))
        return result
    if isinstance(a, list):
        if len(a) != len(b):
            return [{"path": path, "local": a, "official": b}]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, path + f"/{i}")]
    return [] if a == b else [{"path": path, "local": a, "official": b}]


def replay(case, engine, prescribed=None):
    battle = engine(case["fixture"])
    random.seed(case["seed"])
    battle.prepare()
    for side, team in enumerate(case["fixture"]["teams"]):
        for i, data in enumerate(team):
            if data.get("status"):
                battle.apply_status(side * 3 + i, data["status"], data.get("linked"))
    states = [snapshot(battle)]
    executed = []
    for turn, choices in enumerate(case["choices"] if prescribed is None else prescribed):
        if battle.ended:
            break
        random.seed(case["seed"] + turn * 1009 + 1)
        if prescribed is None:
            choices = battle.choose(choices)
        executed.append(choices)
        battle.step(choices)
        states.append(snapshot(battle))
    return states, executed


