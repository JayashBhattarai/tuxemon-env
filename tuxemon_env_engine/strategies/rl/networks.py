# strategies/rl/networks.py
import random
import torch
import torch.nn as nn


def masked_scores(scores, mask):
    if mask is None:
        return scores
    legal = torch.as_tensor(mask, dtype=torch.bool, device=scores.device)
    if legal.shape != scores.shape or not legal.any():
        raise ValueError("Expected one mask entry per action and at least one legal command")
    return scores.masked_fill(~legal, -torch.inf)


def choose_q_action(network, state, action_dim, epsilon, mask):
    if epsilon and random.random() < epsilon:
        legal = (
            range(action_dim) if mask is None else [i for i, allowed in enumerate(mask) if allowed]
        )
        return random.choice(legal)
    with torch.no_grad():
        scores = network(torch.as_tensor(state, dtype=torch.float32))
        return int(masked_scores(scores, mask).argmax().item())


class DQNAI(nn.Module):
    """Deep Q-Network used by the DQN and SARSA agents.

    A simple feed-forward network mapping a flattened battle-state
    vector to Q-values for each discrete action.
    """

    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]

        layers = []
        prev = input_dim
        for hidden in hidden_dims:
            layers.append(nn.Linear(prev, hidden))
            layers.append(nn.ReLU())
            prev = hidden
        layers.append(nn.Linear(prev, output_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def battle_action_features(states, context, action_types):
    """Build move, switch and wait rows in the masked singles action layout."""
    local = states.new_zeros(len(states), 10, 4)
    local[:, :6] = states[:, 25:49].reshape(-1, 6, 4)
    local[:, 6:9, 0] = states[:, 49:52]
    local[:, 6:9, 1] = states[:, 12:15]
    return torch.cat(
        (context[:, None].expand(-1, 10, -1), local, action_types.expand(len(states), -1, -1)),
        dim=-1,
    )


class ActionQNetwork(nn.Module):
    """One shared Q scorer for every candidate, with 15,681 trainable parameters."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        if (input_dim, output_dim) != (52, 10):
            raise ValueError("ActionQNetwork requires the masked singles observation")
        self.context = nn.Sequential(nn.Linear(25, 64), nn.ReLU())
        self.scorer = nn.Sequential(nn.Linear(71, 192), nn.ReLU(), nn.Linear(192, 1))
        self.register_buffer(
            "action_types", nn.functional.one_hot(torch.tensor([0] * 6 + [1] * 3 + [2]), 3).float()
        )

    def forward(self, x):
        states = x.reshape(-1, 52)
        features = battle_action_features(states, self.context(states[:, :25]), self.action_types)
        return self.scorer(features).reshape(*x.shape[:-1], 10)


class PolicyNetwork(nn.Module):
    """Stochastic policy network for the REINFORCE agent."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]

        layers = []
        prev = input_dim
        for hidden in hidden_dims:
            layers.append(nn.Linear(prev, hidden))
            layers.append(nn.ReLU())
            prev = hidden
        layers.append(nn.Linear(prev, output_dim))

        self.net = nn.Sequential(*layers)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        return self.softmax(self.net(x))
