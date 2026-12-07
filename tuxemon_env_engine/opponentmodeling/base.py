"""Common, normalized interface for supervised training and unlabeled deployment."""

from abc import ABC, abstractmethod
import pickle
from pathlib import Path
import numpy as np
from tuxemon_env_engine.config import Config

SCALES = np.array([1.0, 1.0, 4.0, 1.0, 1.0, 100.0])


def feature_vector(features):
    values = np.array([features.get(name, 0.0) for name in Config.FEATURE_NAMES], dtype=float)
    return np.clip(np.nan_to_num(values), 0.0, SCALES) / SCALES


def normalize(weights, labels):
    values = np.array([max(0.0, float(weights.get(label, 0.0))) for label in labels])
    values = np.nan_to_num(values)
    total = values.sum()
    values = values / total if total > 0 else np.ones(len(labels)) / len(labels)
    return dict(zip(labels, map(float, values)))


class BaseOpponentModel(ABC):
    def __init__(self, name):
        self.name = name
        self.labels = tuple(Config.PLAYER_STRATEGIES)
        self.training_data = []
        self.predictions, self.true_labels, self.accuracy_history = [], [], []

    @abstractmethod
    def update(self, features, true_label=None):
        """Labeled training; None means unlabeled deployment observation."""

    @abstractmethod
    def predict_proba(self, features):
        """Pure query returning a normalized distribution over strategy labels."""

    def predict(self, features):
        probabilities = self.predict_proba(features)
        label = max(probabilities, key=probabilities.get)
        return label, probabilities[label]

    def start_episode(self):
        """Reset temporal inference, retaining trained parameters."""

    def finalize(self):
        """Finish batch fitting after all labeled training episodes."""

    def fit_episodes(self, episodes):
        for episode in episodes:
            self.start_episode()
            for features, label in episode:
                if label not in self.labels:
                    raise ValueError("Unknown strategy label: " + label)
                self.update(features, label)
                self.training_data.append((dict(features), label))
        self.finalize()
        self.start_episode()
        return self

    def score_observation(self, features, true_label):
        """Score without teaching the model the held-out opponent's identity."""
        predicted, _ = self.predict(features)
        self.predictions.append(predicted)
        self.true_labels.append(true_label)
        self.accuracy_history.append(int(predicted == true_label))
        return predicted

    def record_prediction(self, features, true_label):
        predicted = self.score_observation(features, true_label)
        self.update(features, true_label)
        return predicted

    def get_accuracy(self, window=100):
        recent = self.accuracy_history[-window:]
        return sum(recent) / len(recent) if recent else 0.0

    def get_total_samples(self):
        return len(self.accuracy_history)

    def reset_accuracy(self):
        self.predictions.clear()
        self.true_labels.clear()
        self.accuracy_history.clear()

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as stream:
            pickle.dump(self, stream)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as stream:
            model = pickle.load(stream)
        if not isinstance(model, cls):
            raise TypeError("Checkpoint is not an opponent model")
        return model
