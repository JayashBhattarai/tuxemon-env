import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F
from tuxemon_env_engine.strategies.rl.networks import battle_action_features


class BattleActorCritic(nn.Module):
    """The same scoring function evaluates each legal move or switch candidate."""

    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(25, 32), nn.Tanh())
        self.scorer = nn.Sequential(nn.Linear(32 + 7, 64), nn.Tanh(), nn.Linear(64, 1))
        self.critic = nn.Sequential(nn.Linear(52, 64), nn.Tanh(), nn.Linear(64, 1))
        self.register_buffer(
            "action_types", F.one_hot(torch.tensor([0] * 6 + [1] * 3 + [2]), 3).float()
        )

    def forward(self, states, legal):
        if legal.shape != (len(states), 10) or not legal.any(dim=1).all():
            raise ValueError("Each state requires at least one legal action")
        features = battle_action_features(states, self.context(states[:, :25]), self.action_types)
        logits = (
            self.scorer(features).squeeze(-1).masked_fill(~legal, torch.finfo(states.dtype).min)
        )
        return logits, self.critic(states).squeeze(-1)


