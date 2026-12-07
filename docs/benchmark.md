# Tuxemon Env v0.1.0

## Battle protocol

This section defines the fixed **reference benchmark**. For general RL and search experiments, the environment also accepts level 100 and custom teams on one or both sides. It first draws the normal fixture, then replaces the requested sides; the same fixture index preserves the other side's species. A supplied roster may mirror the opposing roster. Default moves and neutral stats are derived at the battle level, including evolution-stage restrictions. Explicit moves retain their supplied order and engine fallback commands are still available under their ordinary rules. Observations keep the same shapes and stat scaling at both levels. Reset and step info expose the battle level, and planning snapshots expose it through `level`. A fixture ID identifies the underlying random draw; record custom teams and level alongside it to reproduce a custom matchup.

Each side controls one active member of a three-monster team. The level is 50, tastes are disabled, IVs and training points are zero, and there are no held or trainer items. Six distinct regular species are sampled without replacement from the 393-species pinned catalogue. The exporter supplies the last four eligible level-up techniques and the engine supplies fallback moves. The headless host resolves both commands from the same decision boundary using upstream revision `9e6258ff726b786040a267e8bdbbf037b560285e`. The action queue orders by descending primary order, then by the engine's speed key and sampled tie breaker. Swaps use the pinned queue rules. At the decision boundary the engine replaces a fainted active using the existing automatic policy, applies status hooks, pre-draws accuracy and ticks active recharge. Benched timers pause. A replacement can faint on entry.

A knockout ending the match takes precedence over the 100-turn cap. The surviving team receives +1, the defeated team −1. Both receive zero on intermediate steps, simultaneous defeat, another system ending with no defeated team, or an unresolved battle after turn 100. The last case reports truncation; game endings report termination. A draw counts as zero wins for both players in the published win rate.

## Legal commands and observations

At reset and after every joint step, each agent receives a fresh dictionary from its own perspective. `action_mask` has ten binary entries and becomes all zero after the episode. Slots 0–3 are equipped techniques, 4–5 fallback techniques, 6–8 switches to absolute roster indices 0–2, and 9 wait. Wait is available only when the engine permits it. An illegal or incomplete joint command raises before either actor moves. The nonterminal random-action sampler defaults to the current mask.

`observation` is the frozen PPO's float32 projection:

| Indices | Values in order |
|---|---|
| 0–5, 6–11 | Own and opposing active HP fraction, melee, ranged, armour, dodge and speed; the five stats are divided by 300 |
| 12–17 | Three own and three opposing team HP fractions |
| 18–24 | Own and opposing fractions alive, elapsed turns / 100, two active status flags, own and opposing offensive type indicators (−1, 0 or 1) |
| 25–48 | Six move slots, four values each: expected direct damage / target max HP clipped above at 2, accuracy / 100, remaining recharge / 8, healing power |
| 49–51 | Three own switch matchup scores / 4 |

`roster` is a second float32 tensor with six rows, own team first and roster order preserved. Its 22 columns are species ID, active flag, HP, max HP, melee, ranged, armour, dodge, speed, status index, followed by six (technique ID, remaining recharge) pairs. IDs are the one-based lexicographic vocabulary returned by `tuxemon_env.session.vocabulary()`; zero means absent or unknown. Status indices follow the pinned `StatusCondition` declaration. The synthetic puzzles can contain unnamed monsters. The compact projection alone omits bench timers; new agents may consume both tensors.

## Planning and replay

`env.planning_state(player, random.Random(seed))` returns an independent, open-roster planning position. The root resamples private accuracy and queued tie-break draws. `step_sim(root, joint_slots, seed)` resamples private chance and steps a copy through the engine; repeated calls with the same root, actions and seed reproduce the same continuation. Root and descendant legal slots use the RL mask source. The snapshot is a forward model, so report model access when comparing a planner and a policy-only controller. For trusted evaluator replay use `Session.clone_true_state()` or `tasks.replay_intervention()`. The latter evaluates fixed alternative joint commands from identical engine and continuation-policy streams and returns player 0's signed terminal outcomes. Use multiple future seeds for expected outcome estimates. Python objects are an API convention for trusted local researchers, not a security boundary for hostile submissions.

## Splits and tournament

The installed `assets/splits.json` fixes 1,024 train, 64 dev and 64 test roster seeds. At reset the environment chooses a fixture from its configured split; `options={"fixture": i}` selects a particular index. The episode seed controls reset selection and live chance. Training and tuning use train and dev respectively. The test pool is public for replication. These splits hold out team configurations; species may recur across splits. The historical PPO was trained before this split on a separate scripted training schedule; its original fixtures were not drawn from the new training pool.

The smoke/full reference uses the first 2/8 test fixtures, all ten pairings of five agents, both side assignments, 40/160 games. The seed is 42; fixture i uses battle seed 42 + 100i with separate policy streams at offsets 1 and 2. Agent-order ties in the deterministic damage and PPO policies use the first legal maximizing slot. Lookahead samples one reply per candidate. MCTS and Decoupled UCT use at most 36 transitions, 12 iterations, two rollout turns and the original HP/survival evaluator. Opponent modeling is off. All search policies use the engine. Frozen PPO uses shared per-action scoring trained for 1,536 games against the type-effective script (training seed 720001). The distribution includes only inference weights.

The diagnostic evaluates the six exhaustive starting positions from three matched-pair recharge layouts. Score one opening per position per agent at seed 42 against the set of optimal opening commands for a ten-turn puzzle. The reference prefers faster wins and later losses. Report results as six positions, keeping both timers of each layout together.

## Statistics and versioning

The reference table gives win percentage, percentage of optimal puzzle openings, mean decision latency and effective steps/s. Decision latency includes observation construction, planning-root preparation and policy selection. Effective steps/s divides the focal agent's decision count by its decision time plus the corresponding live turn time, excluding opponent inference. It is a single-process reference metric. Percentile intervals use 2,000 bootstrap resamples of whole roster fixtures (or whole puzzle layouts), seed 814. Intervals describe the finite panel and fixed policies; six puzzles give very coarse precision. Hardware, OS and concurrent load affect timing. The verification command compares every outcome, game length, search transition count and puzzle correctness entry. It excludes timing from equality checks.

A change to rules, mask, rewards, observation layout, evaluation schedule, or reference fixtures requires a new version and reference results. Keep the published tag immutable.


## Reference results

Seed 42, eight held-out rosters, 160 side-swapped games. Each baseline played 64 games, against the four other agents. Opening accuracy covers six exact puzzle positions. Brackets give 95% paired-panel bootstrap intervals. Timing was measured on Windows x64, CPU inference, one PyTorch thread, with other work running. Effective steps/s includes own action selection and the live engine step. Use the command below to measure your installation.

| Baseline | Wins % | Optimal openings % | Decision ms | Effective steps/s |
|---|---:|---:|---:|---:|
| damage_heuristic | 53.1 [43.8, 62.5] | 50.0 [50.0, 50.0] | 0.6 [0.5, 0.9] | 781.6 [644.8, 895.5] |
| lookahead | 46.9 [32.8, 59.4] | 50.0 [50.0, 50.0] | 24.7 [23.5, 25.8] | 39.4 [37.7, 41.3] |
| mcts | 48.4 [34.4, 62.5] | 50.0 [50.0, 50.0] | 113.6 [110.7, 116.1] | 8.8 [8.6, 9.0] |
| decoupled_uct | 57.8 [46.9, 70.3] | 50.0 [50.0, 50.0] | 114.2 [110.0, 117.7] | 8.7 [8.4, 9.0] |
| frozen_ppo | 43.8 [35.9, 53.1] | 50.0 [50.0, 50.0] | 0.9 [0.8, 0.9] | 628.0 [613.3, 643.5] |

```bash
python -m tuxemon_env.reproduce --full --seed 42 --verify
```

The default smoke command runs 40 games. Both modes verify outcomes, game lengths, simulated-transition counts and puzzle decisions against the bundled reference. Machine-dependent timings are printed on each run. The small roster panel and three puzzle layouts limit conclusions about ranking. [Credits and model provenance](../NOTICE.md) · [Citation](../CITATION.cff)
