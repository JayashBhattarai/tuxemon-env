"""Play the two simple Battle Factory controls on both sides of each fixture."""
import argparse
from collections import Counter
import json
from random import Random

from .agents import choose
from .envs import FactoryParallelEnv
from .session import PLAYERS, splits


def run(seed=42):
    totals = Counter(wins=0, losses=0, draws=0, turns=0, replacements=0)
    for fixture in range(len(splits()["test"])):
        for heuristic_side in range(2):
            arena = FactoryParallelEnv(split="test")
            obs, info = arena.reset(seed=seed + fixture, options={"fixture": fixture})
            rng = Random(seed + fixture)
            while arena.agents:
                phase = info[PLAYERS[0]]["phase"]
                totals["turns" if phase == "turn" else "replacements"] += 1
                joint = {}
                for side, player in enumerate(PLAYERS):
                    policy = "damage_heuristic" if side == heuristic_side else "random"
                    joint[player], _ = choose(policy, obs[player], side, rng)
                obs, rewards, _, _, info = arena.step(joint)
            reward = rewards[PLAYERS[heuristic_side]]
            totals[{1: "wins", -1: "losses", 0: "draws"}[reward]] += 1
            arena.close()
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    print(json.dumps(run(parser.parse_args().seed), indent=2))
