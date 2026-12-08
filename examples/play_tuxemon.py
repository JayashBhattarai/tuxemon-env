"""Watch a complete Gymnasium battle in the terminal."""

import argparse

import gymnasium as gym
from tuxemon_env.session import vocabulary


def team_status(rows, names):
    return ", ".join(
        f"{names[int(row[0])]}{'*' if row[1] else ''} {int(row[2])}/{int(row[3])}"
        for row in rows
    )


def action_name(slot, team, names):
    if slot < 6:
        active = next(row for row in team if row[1])
        return names[int(active[10 + 2 * slot])]
    if slot < 9:
        return f"switch to {names[int(team[slot - 6, 0])]}"
    return "wait"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--factory", action="store_true", help="Choose replacements after a knockout")
    args = parser.parse_args()
    names = {index: name for name, index in vocabulary().items()}
    game_id = "TuxemonFactory-v1" if args.factory else "TuxemonBattle-v0"
    with gym.make(f"tuxemon_env:{game_id}") as env:
        obs, info = env.reset(seed=args.seed)
        env.action_space.seed(args.seed)
        print(f"Seed {args.seed} | fixture {info['fixture']} | level {info['level']} | * = active")
        turn = 0
        terminated = truncated = False
        while True:
            if not env.observation_space.contains(obs):
                raise RuntimeError(f"Invalid observation after turn {turn}")
            team, enemy = obs["roster"][:3], obs["roster"][3:]
            print(f"  You: {team_status(team, names)}\n  Foe: {team_status(enemy, names)}")
            if terminated or truncated:
                if obs["action_mask"].any():
                    raise RuntimeError("Finished episode still has legal actions")
                result = "win" if reward > 0 else "loss" if reward < 0 else "draw"
                ending = "turn limit" if truncated else "battle ended"
                print(f"PASS | {result} | {ending} | {turn} turns | reward {reward:+g}")
                return
            mask = obs["action_mask"]
            if not mask.any():
                raise RuntimeError("No legal actions in a live battle")
            slot = int(env.action_space.sample(mask=mask))
            if not mask[slot]:
                raise RuntimeError(f"Sampler returned illegal action {slot}")
            replacement = info.get("phase") == "replacement"
            if not replacement:
                turn += 1
            label = "Replacement" if replacement else f"Turn {turn}"
            print(f"{label}: {action_name(slot, team, names)} (slot {slot})")
            obs, reward, terminated, truncated, info = env.step(slot)


if __name__ == "__main__":
    main()
