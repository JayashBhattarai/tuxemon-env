"""Official element chart, loaded from the generated reference data."""

import json
from pathlib import Path


class TypeChart:
    """Share a chart; distinguish move damage from matchup heuristics."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            instance = super().__new__(cls)
            instance._chart = {}
            for path in sorted((Path(__file__).parents[1] / "element").glob("*.json")):
                data = json.loads(path.read_text(encoding="utf-8"))
                instance._chart[data["slug"]] = {
                    entry["against"]: entry["multiplier"] for entry in data["types"]
                }
            cls._instance = instance
        return cls._instance

    @staticmethod
    def normalize(elements):
        if isinstance(elements, str):
            elements = [elements]
        return [element.strip().lower() for element in elements]

    def get_multiplier(self, move_element: str, defender_element: str) -> float:
        return self._chart[move_element.lower()][defender_element.lower()]

    def effectiveness(self, attack_elements, defender_elements) -> float:
        score = 1.0
        for attack in self.normalize(attack_elements):
            for defense in self.normalize(defender_elements):
                score *= self.get_multiplier(attack, defense)
        return min(4.0, max(0.25, score))

    def get_move_multiplier(self, move, defender) -> float:
        return self.effectiveness(move.elements, defender.element)

    def get_matchup_score(self, attacker, defender) -> float:
        """Species-type heuristic for switching; do not use for move damage."""
        return self.effectiveness(attacker.element, defender.element)

    def get_defensive_score(self, attacker, defender) -> float:
        return self.get_matchup_score(attacker, defender)

    @property
    def element_types(self):
        return list(self._chart)
