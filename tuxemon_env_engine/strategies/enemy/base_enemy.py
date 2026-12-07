# strategies/enemy/base_enemy.py
from typing import Optional
from tuxemon_env_engine.strategies.base import BaseAI
from tuxemon_env_engine.core.type_chart import TypeChart
from tuxemon_env_engine.opponentmodeling.base import BaseOpponentModel
from tuxemon_env_engine.opponentmodeling.feature_extractor import FeatureExtractor


class BaseEnemyAI(BaseAI):
    """Base class for enemy AIs with opponent modeling support"""

    def __init__(self, team, opponent_team, opponent_model: Optional[BaseOpponentModel] = None):
        super().__init__(team, opponent_team)
        self.opponent_model = opponent_model
        self.type_chart = TypeChart()
        self.battle = None
        self.features = FeatureExtractor()
        from tuxemon_env_engine.strategies.search import settings

        self.max_transitions = settings()["transitions"]
        self.nodes_evaluated = 0

    def bind_battle(self, battle):
        if not (
            (self.team is battle.team1 and self.opponent_team is battle.team2)
            or (self.team is battle.team2 and self.opponent_team is battle.team1)
        ):
            raise ValueError("Policy teams must belong to the bound battle")
        self.battle = battle
        self.features.reset()
        if self.opponent_model:
            self.opponent_model.start_episode()
        return self

    def observe_turn(self, observation):
        self.features.update(observation)
        if self.opponent_model:
            self.opponent_model.update(self.features.extract())

    def opponent_distribution(self):
        if hasattr(self.opponent_model, "predict_actions"):
            return None
        if self.opponent_model is None or self.features.turns_seen() == 0:
            return None
        return self.opponent_model.predict_proba(self.features.extract())

    def update_opponent_model(self, features: dict):
        """Update opponent model with latest observations"""
        if self.opponent_model:
            self.opponent_model.update(features)
