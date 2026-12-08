"""Replay side-swapped PPO/MCTS battles against recorded research trajectories."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tests/fixtures/policy_replays.json"


def package_game(seed, side):
    from tuxemon_env import BattleParallelEnv
    from tuxemon_env.agents import choose

    env = BattleParallelEnv()
    obs, _ = env.reset(seed=seed, options={"research_seed": seed})
    rng = random.Random(seed + 1)
    rows = []
    while env.agents:
        joint = {}
        for seat, player in enumerate(env.possible_agents):
            if seat == side:
                slot, _ = choose("frozen_ppo", obs[player], seat, rng)
            else:
                slot, nodes = choose("mcts", obs[player], seat, rng, env.planning_state(player, rng))
            joint[player] = slot
        obs, rewards, _, _, _ = env.step(joint)
        rows.append([joint["player_0"], joint["player_1"], nodes])
    env.close()
    return [rows, rewards["player_0"]]


def research_game(seed, side, model):
    from battling_simulator.utils.sample_data import create_sample_battle
    from battling_simulator.experiments.rl_comparison import command_slots, encode_state
    from battling_simulator.evaluation.battle_tester import _RandomStream
    from battling_simulator.strategies.enemy.mcts_ai import MonteCarloRolloutAI
    from battling_simulator.strategies.search import teams, terminal

    engine, policy = _RandomStream(seed), _RandomStream(seed + 1)
    with engine.active():
        battle = create_sample_battle().battle
    rows = []
    while not terminal(battle):
        own, other = teams(battle, side)
        slots, mask = command_slots(own)
        with torch.inference_mode():
            logits, _ = model(torch.from_numpy(encode_state(battle, own, other))[None],
                              torch.tensor([mask], dtype=torch.bool))
        ppo = int(logits.argmax())
        with policy.active():
            branch = deepcopy(battle)
            for monster in branch.active_monsters:
                branch.set_tech_hit(monster)
            for _, pending in branch.action_queue.pending:
                pending.sub_priority = random.random()
            search_team, opponent = teams(branch, 1 - side)
            planner = MonteCarloRolloutAI(search_team, opponent, num_iterations=12,
                                          rollout_depth=2).bind_battle(branch)
            planner.max_transitions = 36
            action = planner.select_action()
            search = next(i for i, a in command_slots(search_team)[0].items() if a == action)
        commands = [slots[ppo], command_slots(other)[0][search]]
        indices = [ppo, search]
        if side:
            commands.reverse()
            indices.reverse()
        rows.append(indices + [planner.nodes_evaluated])
        with engine.active():
            battle.execute_turn(*(a.value if a is not None else None for a in commands))
    return [rows, int(battle.team2.is_defeated()) - int(battle.team1.is_defeated())]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-checkout", type=Path)
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.research_checkout:
        sys.path.insert(0, str(args.research_checkout.resolve()))
        from battling_simulator.strategies.rl.masked_ppo import BattleActorCritic
        checkpoint = args.research_checkout / "battling_simulator/data/runs/rl-planner-matches/20261120T130405630672Z/ppo-more-720001.pt"
        model = BattleActorCritic()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
        model.eval()
    elif args.record:
        parser.error("Recording fixtures requires the independent research checkout")
    results = {}
    for seed in (7, 42):
        for side in (0, 1):
            game = (research_game(seed, side, model)
                    if args.research_checkout else package_game(seed, side))
            results[f"{seed}/{side}"] = game
            print(f"seed={seed} PPO side={side} turns={len(game[0])} player_0_reward={game[1]}")
    if args.record:
        args.record.write_text(json.dumps(results) + "\n", encoding="utf8")
    elif results != json.loads(REFERENCE.read_text()):
        raise SystemExit("Policy trajectory mismatch")
