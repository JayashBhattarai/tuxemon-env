"""Reference policies; player input consists of observations and a sampled planning root."""
from functools import lru_cache
import numpy as np

from tuxemon_env_engine.strategies.enemy.mcts_ai import MonteCarloRolloutAI, DecoupledUCT
from tuxemon_env_engine.strategies.enemy.heuristic_ai import DirectGreedyAI
from tuxemon_env_engine.strategies.search import action_key, teams
from .session import ASSETS, chance, legal_slots

NAMES = ("damage_heuristic", "lookahead", "mcts", "decoupled_uct", "frozen_ppo")
SEARCH = {"lookahead": DirectGreedyAI, "mcts": MonteCarloRolloutAI, "decoupled_uct": DecoupledUCT}


@lru_cache(None)
def frozen_model():
    import torch
    from .ppo import BattleActorCritic
    with torch.random.fork_rng(devices=[]):
        model = BattleActorCritic()
    model.load_state_dict(torch.load(ASSETS / "ppo.pt", map_location="cpu", weights_only=True))
    return model.eval()


def choose(name, obs, side, rng, snapshot=None):
    mask = obs["action_mask"].astype(bool)
    if name == "random":
        return int(rng.choice(np.flatnonzero(mask))), 0
    if name == "damage_heuristic":
        moves = np.flatnonzero(mask[:6])
        if len(moves):
            return int(max(moves, key=lambda a: obs["observation"][25 + 4*a])), 0
        switches = np.flatnonzero(mask[6:9])
        if len(switches):
            return int(6 + max(switches, key=lambda a: obs["observation"][49+a])), 0
        return 9, 0
    if name == "frozen_ppo":
        import torch
        with torch.inference_mode():
            logits, _ = frozen_model()(torch.from_numpy(obs["observation"][None]),
                                       torch.from_numpy(mask[None]))
            return int(logits.argmax()), 0
    cls = SEARCH[name]
    battle = snapshot._battle
    with chance(rng):
        policy = cls(*teams(battle, side)).bind_battle(battle)
        policy.max_transitions = 36
        if name == "lookahead":
            policy.chance_samples = 1
        else:
            policy.num_iterations, policy.rollout_depth = 12, 2
        selected = action_key(policy.select_action())
        return next(index for index, action in legal_slots(battle, side).items()
                    if action_key(action) == selected), policy.nodes_evaluated

