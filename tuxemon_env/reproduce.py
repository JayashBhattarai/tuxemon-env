"""Run seeded, side-swapped cross-play and score all six recharge positions."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
import platform

import numpy as np

from .agents import NAMES, frozen_model
from .session import ASSETS, splits
from .tasks import full_battle, recharge_endgames


def summarize(rows):
    # Rows are roster-level sums: wins, games, turns, decision ns, live-engine ns.
    a = np.asarray(rows, dtype=float)
    rng = np.random.default_rng(814)
    totals = a[rng.integers(len(a), size=(2000, len(a)))].sum(axis=1)
    def metrics(s):
        w, games, turns, cost, engine = s.T
        return np.array([100*w/games, cost/turns/1e6, 1e9*turns/(cost+engine)]).T
    values = metrics(a.sum(axis=0))
    bounds = np.percentile(metrics(totals), [2.5, 97.5], axis=0)
    return [[round(v, 3), round(lo, 3), round(hi, 3)] for v, (lo, hi) in zip(values, bounds.T)]


def run(seed, full):
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        raise SystemExit('Install the benchmark extra from the project root: python -m pip install ".[benchmark]"') from exc
    torch.set_num_threads(1)
    frozen_model()
    pool = splits()["test"][:8 if full else 2]
    scores = defaultdict(list)
    outcomes = []
    for i, roster_seed in enumerate(pool):
        sums = {n: np.zeros(5) for n in NAMES}
        for pair in combinations(NAMES, 2):
            for names in (pair, pair[::-1]):
                result, turns, calls, cost, engine = full_battle(roster_seed, seed+i*100, names)
                outcomes.append([i, *names, result, turns, *calls])
                for side, name in enumerate(names):
                    win = (result if side == 0 else -result) == 1
                    sums[name] += (win, 1, turns, cost[side], engine)
        for name in NAMES:
            scores[name].append(sums[name])
    puzzles = recharge_endgames(seed)
    table = {}
    for n in NAMES:
        layout_means = defaultdict(list)
        for layout, _, name, correct in puzzles:
            if name == n:
                layout_means[layout].append(correct)
        groups = np.array([np.mean(vals) for vals in layout_means.values()])
        draws = np.random.default_rng(814).choice(groups, (2000, len(groups))).mean(axis=1)
        table[n] = dict(zip(("win_pct", "decision_ms", "steps_per_s"), summarize(scores[n])))
        table[n]["opening_pct"] = [round(float(v)*100, 3) for v in
                                   (groups.mean(), *np.percentile(draws, [2.5, 97.5]))]
    return {"seed": seed, "pairs": len(pool), "games": outcomes,
            "puzzles": [list(r) for r in puzzles], "table": table}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--json", metavar="PATH")
    args = parser.parse_args()
    result = run(args.seed, args.full)
    if args.verify:
        with (ASSETS / ("full.json" if args.full else "smoke.json")).open() as f:
            expected = json.load(f)
        for key in ("seed", "pairs", "games", "puzzles"):
            if result[key] != expected[key]:
                raise SystemExit(f"Reference mismatch in {key}")
    if args.json:
        from pathlib import Path
        Path(args.json).write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(f"{len(result['games'])} games; six puzzle positions; {platform.platform()}")
    print("agent | wins % | optimal openers % | decision ms | steps/s (95% roster/layout intervals)")
    for name, row in result["table"].items():
        print(name, *(f"{v:.1f} [{lo:.1f},{hi:.1f}]" for v, lo, hi in
              (row[k] for k in ("win_pct", "opening_pct", "decision_ms", "steps_per_s"))), sep=" | ")


if __name__ == "__main__":
    main()

