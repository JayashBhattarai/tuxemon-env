# utils/sample_data.py
"""
Data loading utilities for Tuxemon battles.

Loads monster/technique JSON data and builds Monster, Move, Team objects.
Provides create_sample_battle() for generating random battle scenarios.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
from copy import deepcopy

from tuxemon_env_engine.models.base_models import Move, Monster
from tuxemon_env_engine.models.team import Team
from tuxemon_env_engine.models.level_profile import at_level
from tuxemon_env_engine.core.battle_simulator import BattleSimulator

BASE_DIR = Path(__file__).parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"


@dataclass
class BattleData:
    """Container for a generated battle scenario.

    Attributes
    ----------
    team1 : Team
        Player team (team1 in BattleSimulator)
    team2 : Team
        Enemy team (team2 in BattleSimulator)
    battle : BattleSimulator
        Ready-to-run battle simulator instance
    """

    team1: Team
    team2: Team
    battle: BattleSimulator


def load_technique_data(json_path: str) -> List[Dict]:
    """Load technique data from JSON file.

    Parameters
    ----------
    json_path : Path to techniques.json

    Returns
    -------
    List of technique dictionaries from the JSON file.

    Raises
    ------
    FileNotFoundError
        If the explicitly requested path does not exist.
    """
    path = Path(json_path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["techniques"]


def create_move_from_data(technique: Dict) -> Move:
    """Build an independent technique with all official combat metadata."""
    elements = technique["type"]
    if isinstance(elements, str):
        elements = [elements]
    source = deepcopy(technique.get("source_data", {}))
    return Move(
        name=technique["name"],
        power=float(technique["power"]),
        element=elements[0] if elements else "",
        elements=elements,
        accuracy=float(technique["accuracy"]) * 100,
        move_type=technique.get("range", "melee"),
        slug=technique.get("slug", ""),
        effects=deepcopy(technique.get("effects", [])),
        speed=technique.get("speed", "normal"),
        recharge=technique.get("recharge", 0),
        potency=technique.get("potency", 0),
        target=deepcopy(technique.get("target", {})),
        runtime_supported=technique.get("runtime_supported", True),
        source_data=source,
        runtime_issues=list(technique.get("runtime_issues", [])),
        healing_power=source.get("healing_power", 0),
        sort=source.get("sort", "damage"),
    )


def create_move_pool(techniques_path: str) -> Dict[str, Move]:
    """Map canonical slugs and display aliases to independent technique templates."""
    records = load_technique_data(techniques_path)
    pool = {row.get("slug", row["name"].lower()): create_move_from_data(row) for row in records}
    for row in records:
        pool.setdefault(row["name"].lower(), pool[row.get("slug", row["name"].lower())])
    return pool


def load_monster_data(json_path: str) -> List[Dict]:
    """Load monster data from JSON file.

    Parameters
    ----------
    json_path : Path to tuxemon_data.json

    Returns
    -------
    List of monster dictionaries from the JSON file.

    Raises
    ------
    FileNotFoundError
        If the explicitly requested path does not exist.
    """
    path = Path(json_path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["monsters"]


def create_monster_from_data(monster_data: Dict, move_pool: Dict[str, Move]) -> Monster:
    """Create a Monster instance from JSON data.

    Parameters
    ----------
    monster_data : Single monster dictionary from tuxemon_data.json
    move_pool : Dict mapping move name → Move instance

    Returns
    -------
    Monster instance with stats, type, and up to 4 moves.
    """
    monster_moves = []
    for move_name in monster_data["moves"][:4]:
        move_key = move_name.lower()
        if move_key in move_pool:
            if not move_pool[move_key].runtime_supported:
                raise ValueError(f"Unsupported selected technique: {move_name}")
            monster_moves.append(deepcopy(move_pool[move_key]))
        else:
            raise ValueError(f"Move '{move_name}' not found for monster '{monster_data['name']}'")

    monster_type = monster_data["type"]
    if isinstance(monster_type, str):
        monster_type = [monster_type]
    elif not isinstance(monster_type, list):
        raise ValueError(f"Invalid type format for monster {monster_data['name']}")

    return Monster(
        name=monster_data["name"],
        hp=monster_data["stats"]["hp"],
        max_hp=monster_data["stats"]["hp"],
        melee=monster_data["stats"]["melee"],
        ranged=monster_data["stats"]["ranged"],
        armour=monster_data["stats"]["armour"],
        dodge=monster_data["stats"]["dodge"],
        speed=monster_data["stats"]["speed"],
        element=monster_type,
        moves=monster_moves,
        level=monster_data.get("level", 50),
        slug=monster_data.get("slug", ""),
        source_data=deepcopy(monster_data.get("source_data", {})),
        taste_cold=monster_data.get("stat_profile", {}).get("taste_cold"),
        taste_warm=monster_data.get("stat_profile", {}).get("taste_warm"),
        fallback_moves=[
            deepcopy(move_pool[row["technique"]])
            for row in monster_data.get("moveset", [])
            if row.get("learning_method") == "fallback"
        ],
    )


def select_random_team(available_monsters: Dict[str, Monster], size: int = 3) -> List[Monster]:
    """Randomly select a team of unique monsters.

    Parameters
    ----------
    available_monsters : Dict mapping monster name → Monster instance
    size : Number of monsters to select (default 3)

    Returns
    -------
    List of selected Monster instances.
    """
    monster_names = list(available_monsters.keys())
    selected_names = random.sample(monster_names, size)
    return [available_monsters[name] for name in selected_names]


def _custom_roster(entries, records, level, player):
    if not isinstance(entries, (list, tuple)) or len(entries) != 3:
        raise ValueError(f"{player} must supply exactly three monsters")
    result = []
    for index, entry in enumerate(entries):
        path = f"{player}[{index}]"
        if isinstance(entry, str):
            entry = {"species": entry}
        if not isinstance(entry, dict) or set(entry) - {"species", "moves"}:
            raise ValueError(f"{path} must be a species slug or a species/moves mapping")
        slug = entry.get("species")
        if not isinstance(slug, str) or slug not in records:
            raise ValueError(f"{path}: unknown or unavailable species {slug!r}")
        profile = at_level(records[slug], level)
        if "moves" in entry:
            moves = entry["moves"]
            if (not isinstance(moves, (list, tuple)) or not 1 <= len(moves) <= 4
                    or not all(isinstance(move, str) for move in moves)
                    or len(set(moves)) != len(moves)):
                raise ValueError(f"{path}: supply one to four distinct technique slugs")
            eligible = profile[f"eligible_moves_at_level_{level}"] or profile["moves"]
            for move in moves:
                if move not in eligible:
                    raise ValueError(f"{path}: {slug} cannot equip {move!r} at level {level}")
            profile["moves"] = list(moves)
        result.append(profile)
    return result


def create_sample_battle(
    monsters_json_path: str = None,
    techniques_json_path: str = None,
    verbose: bool = False,
    include_threats: bool = False,
    level: int = 50,
    items_enabled: bool = False,
    held_policy: str = 'none',
    inventory: dict = None,
    moveset_level: int = None,
    teams=None,
) -> BattleData:
    """Create a sample battle with randomly selected teams.

    Generates two teams of 3 random monsters each and returns a BattleData
    container with both teams and a ready-to-use BattleSimulator.

    Parameters
    ----------
    monsters_json_path : Optional path to tuxemon_data.json
    techniques_json_path : Optional path to techniques.json
    verbose : If True, prints the selected team rosters.
    include_threats : If True, also sample upstream threat entries (txmn_id 0).
    moveset_level : Optional learnset level for a controlled comparison. Stats
        and battle effects still use the requested battle level.

    Returns
    -------
    BattleData with .team1, .team2, and .battle attributes.
    """

    if monsters_json_path is None:
        monsters_json_path = RAW_DATA_DIR / "tuxemon_data.json"
    if techniques_json_path is None:
        techniques_json_path = RAW_DATA_DIR / "techniques.json"

    # Convert to string for compatibility
    monsters_json_path = str(monsters_json_path)
    techniques_json_path = str(techniques_json_path)

    monster_data = load_monster_data(monsters_json_path)
    move_pool = create_move_pool(techniques_json_path)

    # Sample records before constructing objects: only six combatants need copies.
    roster = [
        record for record in monster_data if include_threats or not record.get("is_threat", False)
    ]
    selected = []
    for record in random.sample(roster, 6):
        profile = at_level(record, level)
        if moveset_level is not None and moveset_level != level:
            profile["moves"] = at_level(record, moveset_level)["moves"]
        selected.append(profile)
    if teams is not None:
        if not isinstance(teams, dict) or set(teams) - {"player_0", "player_1"}:
            raise ValueError("teams must be a mapping keyed by player_0 or player_1")
        records = {record["slug"]: record for record in roster}
        for side, player in enumerate(("player_0", "player_1")):
            if player in teams:
                selected[3*side:3*side+3] = _custom_roster(teams[player], records, level, player)
    team1_monsters = [create_monster_from_data(record, move_pool) for record in selected[:3]]
    team2_monsters = [create_monster_from_data(record, move_pool) for record in selected[3:]]

    if verbose:
        print("Team 1:", [m.name for m in team1_monsters])
        print("Team 2:", [m.name for m in team2_monsters])

    team1 = Team(team1_monsters, "Player")
    team2 = Team(team2_monsters, "Opponent")
    from tuxemon_env_engine.engine.items import configure_items
    for team in (team1, team2):
        configure_items(team, items_enabled, held_policy, inventory)
    battle = BattleSimulator(team1, team2, level=level)

    return BattleData(team1=team1, team2=team2, battle=battle)
