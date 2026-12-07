# config.py
"""
Central configuration for the Tuxemon NPC AI research pipeline.

Defines filesystem layout, battle constants, damage formulas, player/enemy
strategy registries, opponent-modeling method lists, and experiment settings.
"""

import os
import json
from pathlib import Path


class Config:
    RULESET = os.environ.get("TUXEMON_RULESET", "frontier-3v3-l50-v5")
    BATTLE_LEVEL = int(os.environ.get("TUXEMON_BATTLE_LEVEL", "50"))
    ITEMS_ENABLED = os.environ.get("TUXEMON_ITEMS_ENABLED", "0") == "1"
    HELD_POLICY = os.environ.get("TUXEMON_HELD_POLICY", "none")
    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
    AI_VERSION = "engine-search-om-v1"
    OUTPUT_DIR = os.environ.get(
        "TUXEMON_OUTPUT_DIR", os.path.join(DATA_DIR, "runs", RULESET, AI_VERSION)
    )
    PROCESSED_DIR = os.path.join(OUTPUT_DIR, "processed")
    MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
    FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
    METRICS_DIR = os.path.join(OUTPUT_DIR, "metrics")
    CSV_DIR = os.path.join(OUTPUT_DIR, "csv")
    LOGS_DIR = os.path.join(OUTPUT_DIR, "logs")
    REPORTS_DIR = os.path.join(OUTPUT_DIR, "reports")

    # Battle constants
    MAX_TURNS = 100
    TEAM_SIZE = 3
    BASE_LEVEL = 50

    # Player strategies to test against
    PLAYER_STRATEGIES = [
        "random",
        "max_damage",
        "type_effective",
        "frequent_switch",
        "type_and_switch",
        "setup",
    ]

    # Enemy AIs for Part 1
    ENEMY_AIS = ["strategic", "mdp", "mcts", "beam", "greedy"]

    # Opponent modeling methods for Part 2
    OM_METHODS = [
        "none",
        "naive_bayes",
        "hmm",
        "bayesian_net",
        "cbr",
        "knn",
        "pattern",
        "bandit",
        "exp3",
        "ensemble",
        "stacking",
        "random_forest",
        "kmeans",
    ]

    # Feature names for opponent modeling
    FEATURE_NAMES = [
        "move_variety",
        "switch_rate",
        "type_match",
        "status_usage",
        "setup_usage",
        "avg_damage",
    ]

    # Experiment settings
    DEFAULT_BATTLES_PER_COMBO = 100
    CONFIDENCE_INTERVAL = 0.95
    RANDOM_SEED = 42
    SEARCH_BUDGET = os.environ.get("TUXEMON_SEARCH_BUDGET", "standard")

    # Generated official element files are the sole type-chart authority.
    TYPE_EFFECTIVENESS = {}
    for _path in sorted((Path(BASE_DIR) / "element").glob("*.json")):
        _data = json.loads(_path.read_text(encoding="utf-8"))
        TYPE_EFFECTIVENESS[_data["slug"]] = {
            row["against"]: row["multiplier"] for row in _data["types"]
        }
    ELEMENT_TYPES = list(TYPE_EFFECTIVENESS)

    @classmethod
    def configure_evaluation(cls, battle_format, output_dir):
        """Publish settings and paths to this process and spawned Windows workers."""
        cls.BATTLE_LEVEL = battle_format.level
        cls.ITEMS_ENABLED = battle_format.items_enabled
        cls.HELD_POLICY = battle_format.held_policy
        cls.RULESET = battle_format.key
        cls.OUTPUT_DIR = os.path.abspath(output_dir)
        os.environ.update(
            TUXEMON_BATTLE_LEVEL=str(cls.BATTLE_LEVEL),
            TUXEMON_ITEMS_ENABLED=str(int(cls.ITEMS_ENABLED)),
            TUXEMON_HELD_POLICY=cls.HELD_POLICY,
            TUXEMON_RULESET=cls.RULESET,
            TUXEMON_OUTPUT_DIR=cls.OUTPUT_DIR,
        )
        for name in ("PROCESSED", "MODEL", "FIGURES", "METRICS", "CSV", "LOGS", "REPORTS"):
            folder = "models" if name == "MODEL" else name.lower()
            setattr(cls, name + "_DIR", os.path.join(cls.OUTPUT_DIR, folder))

    @classmethod
    def ensure_dirs(cls):
        """Create all necessary directories"""
        for dir_path in [
            cls.RAW_DATA_DIR,
            cls.PROCESSED_DIR,
            cls.MODEL_DIR,
            cls.FIGURES_DIR,
            cls.METRICS_DIR,
            cls.CSV_DIR,
            cls.LOGS_DIR,
            cls.REPORTS_DIR,
        ]:
            os.makedirs(dir_path, exist_ok=True)
