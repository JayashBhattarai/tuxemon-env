# Validation for v0.1.0

Run these commands from the repository root with Python 3.10:

```sh
python -m pip install -e ".[test,benchmark]"
python -m pytest -q
python -m tuxemon_env.reproduce --seed 42 --verify
python -m tuxemon_env.reproduce --seed 42 --full --verify
```

The environment targets Python 3.10, matching the [pinned Tuxemon Windows installer](https://github.com/Tuxemon/Tuxemon/blob/9e6258ff726b786040a267e8bdbbf037b560285e/.github/workflows/installer_windows.yml). The suite exercises the registered Gymnasium ID as well as the direct Python constructors. Format coverage includes random teams, fixed and partially specified rosters, per-episode overrides, level-locked moves, legal masks, search branches, and matching observations for both control interfaces.

All three README examples ran from the installed core-only wheel with PyTorch absent. All 411 level-100 profiles derived from the bundled catalogue matched the research simulator's level-100 export for level, stats and default moves. From the installed wheel, MCTS and frozen PPO completed the same custom level-100 matchup with side assignments reversed. These games exercise interoperability; the PPO checkpoint was trained at level 50.

The optional reference suite uses random level-50 teams. The smoke run covers 40 games and the full run covers 160 games. Both also score six puzzle positions. The verifier compares winners, game lengths, simulated-transition counts and optimal-opening scores. Timing varies by machine. The tests also check the bundled reference JSON and PPO weights against their SHA-256 hashes (LF normalization for text).

Engine parity has two independent checks. The numerical and lifecycle tests exercise damage, speed, recharge, status and action processing, and the replay tests compare local traces with recorded outputs from a separately loaded official engine. For source verification, provide a checkout at the exact upstream revision:

```sh
git clone https://github.com/Tuxemon/Tuxemon.git upstream-reference
git -C upstream-reference checkout 9e6258ff726b786040a267e8bdbbf037b560285e
python scripts/verify_upstream_port.py --upstream upstream-reference
```

The source verifier checked 140 retained definitions across 72 files against that checkout. The CI workflow runs the verifier, package tests and installed-package smoke reproduction. The larger historical 984-scenario campaign was a separate simulator study. This release exercises selected official traces and does not rerun that campaign in CI.

The interoperability tests exercise both official API checkers, joint submissions in reversed dictionary order, illegal actions, isolated branch simulation, hidden accuracy resampling, per-side observations, capped episodes, and replay forks. Deterministic comparisons apply to fixed configurations rather than wall-clock deadlines.

