# opponent_modeling/feature_extractor.py
"""
FeatureExtractor
================
Maintains a rolling window of per-turn observations and converts them into
a fixed-length numeric feature vector that every opponent-model can consume.

Expected keys in a *battle_turn* dict
--------------------------------------
  move_name          (str)   – name of the move used this turn (may be None)
  switched           (bool)  – did the opponent switch this turn?
  damage_percent     (float) – HP% damage dealt (0-100)
  type_effectiveness (float) – type multiplier (0.5 / 1.0 / 2.0 / 4.0 …)
  was_status         (bool)  – was the move a status / utility move?
  was_setup          (bool)  – was the move a stat-boost / setup move?
"""

from typing import Dict, List
import numpy as np

from tuxemon_env_engine.config import Config


class FeatureExtractor:
    """
    Converts a sliding window of turns into native-unit features. Models apply
    common scaling through base.feature_vector (including damage and type units).

    Parameters
    ----------
    window_size : int
        Number of turns to look back when computing features (default 5).
    """

    FEATURE_NAMES: List[str] = Config.FEATURE_NAMES  # canonical order

    def __init__(self, window_size: int = 5):
        if window_size < 1:
            raise ValueError("window_size must be positive")
        self.window_size = window_size
        self._reset_histories()

    # ── Public API ────────────────────────────────────────────────────────────

    def update(self, battle_turn: Dict):
        """
        Push one turn of raw observations into the rolling histories.

        Parameters
        ----------
        battle_turn : Dict with the keys documented in the module docstring.
        """
        move_name = battle_turn.get("move_name")
        self._move_names.append(move_name if move_name else "__none__")
        self._switch_hist.append(bool(battle_turn.get("switched", False)))
        self._damage_hist.append(float(battle_turn.get("damage_percent", 0.0)))
        self._type_hist.append(float(battle_turn.get("type_effectiveness", 1.0)))
        self._status_hist.append(bool(battle_turn.get("was_status", False)))
        self._setup_hist.append(bool(battle_turn.get("was_setup", False)))
        self._trim()

    def extract(self) -> Dict[str, float]:
        """
        Compute and return a feature dict from the current window.

        Uses the available prefix; returns zeros before any observations.
        """
        n = len(self._move_names)
        if n == 0:
            return {f: 0.0 for f in self.FEATURE_NAMES}

        w = min(n, self.window_size)  # effective window (may be < window_size early-game)

        moves = self._move_names[-w:]
        switches = self._switch_hist[-w:]
        damage = self._damage_hist[-w:]
        types = self._type_hist[-w:]
        status = self._status_hist[-w:]
        setup = self._setup_hist[-w:]

        actual_moves = [move for move in moves if move != "__none__"]
        move_variety = len(set(actual_moves)) / len(actual_moves) if actual_moves else 0.0
        switch_rate = sum(switches) / w
        type_match = float(np.mean(types))
        status_usage = sum(status) / w
        setup_usage = sum(setup) / w
        avg_damage = float(np.mean(damage))

        return {
            "move_variety": round(move_variety, 4),
            "switch_rate": round(switch_rate, 4),
            "type_match": round(type_match, 4),
            "status_usage": round(status_usage, 4),
            "setup_usage": round(setup_usage, 4),
            "avg_damage": round(avg_damage, 4),
        }

    def extract_array(self) -> np.ndarray:
        """Return features as a numpy array in canonical FEATURE_NAMES order."""
        d = self.extract()
        return np.array([d[f] for f in self.FEATURE_NAMES], dtype=np.float32)

    def is_ready(self) -> bool:
        """True once at least *window_size* turns have been observed."""
        return len(self._move_names) >= self.window_size

    def reset(self):
        """Clear all histories (call between battles)."""
        self._reset_histories()

    def turns_seen(self) -> int:
        return len(self._move_names)

    # ── Private ───────────────────────────────────────────────────────────────

    def _reset_histories(self):
        self._move_names: List[str] = []
        self._switch_hist: List[bool] = []
        self._damage_hist: List[float] = []
        self._type_hist: List[float] = []
        self._status_hist: List[bool] = []
        self._setup_hist: List[bool] = []

    def _trim(self):
        """Keep only the last *window_size* entries in every history."""
        limit = self.window_size
        for lst in (
            self._move_names,
            self._switch_hist,
            self._damage_hist,
            self._type_hist,
            self._status_hist,
            self._setup_hist,
        ):
            if len(lst) > limit:
                del lst[:-limit]
