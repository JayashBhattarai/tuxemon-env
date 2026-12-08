# Tuxemon Env 1.0 researcher guide

## Choose the battle you want to study

| Gymnasium ID | Single-agent / parallel constructors | After a knockout |
|---|---|---|
| `TuxemonFactory-v1` | `FactoryEnv`, `FactoryParallelEnv` | The owner chooses a living reserve. The surviving opponent stays in. |
| `TuxemonBattle-v0` | `BattleEnv`, `BattleParallelEnv` | The historical host automatically fills the vacancy. Use this for prior reference scores. |

Both formats use open-roster 3v3 singles, one active monster per side, items off, and level 50 by default. Both support level 100 and custom teams. Techniques have recharge timers. A voluntary switch is a normal battle command and competes in the action queue. The Factory rule follows 勝ち抜き (set style). いれかえ (shift style) would additionally offer the surviving trainer a free switch when the opponent sends a replacement.

### What the original game does

Tuxemon v0.5 fills empty positions before the next normal decision. On the opening turn it supplies the leads. On later turns it opens the human player's monster menu for their vacant position. The menu accepts a living monster outside the active field. An NPC with one candidate sends it out. With several, its configured switch policy can choose, for example, the healthiest candidate. Without a strategy it uses the first available reserve. The vacancy check gives a surviving trainer no extra switch. [Combat decisions and player menu](https://github.com/Tuxemon/Tuxemon/blob/v0.5/tuxemon/states/combat_state.py) · [Vacancy handling](https://github.com/Tuxemon/Tuxemon/blob/v0.5/tuxemon/combat/session.py) · [NPC selection](https://github.com/Tuxemon/Tuxemon/blob/v0.5/tuxemon/ai/manager.py)

Pokémon Showdown sends a replacement request to the trainer who needs to switch. poke-env exposes forced switches and available reserves. PokéChamp reads that request in its bundled poke-env client. Factory represents the same decision in a simultaneous API. When both sides need replacements, they submit together and each must commit before seeing the other's selection. [Showdown protocol](https://github.com/smogon/pokemon-showdown/blob/master/sim/SIM-PROTOCOL.md) · [poke-env battle interface](https://poke-env.readthedocs.io/en/latest/modules/battle.html) · [PokéChamp battle parser](https://github.com/sethkarten/pokechamp/blob/main/poke_env/environment/battle.py)

## Install and watch a battle

Use Python 3.10. The core package includes the engine and catalogue. Save the [standalone example](https://raw.githubusercontent.com/JayashBhattarai/tuxemon-env/v1.0.0/examples/play_tuxemon.py) in any folder.

```sh
python -m pip install tuxemon-env==1.0.0
python play_tuxemon.py --factory --seed 42
```

## Run an RL episode

```python
import gymnasium as gym

with gym.make("tuxemon_env:TuxemonFactory-v1", split="train") as env:
    obs, info = env.reset(seed=42)
    env.action_space.seed(42)
    while info["phase"] != "finished":
        slot = env.action_space.sample(mask=obs["action_mask"])
        obs, reward, terminated, truncated, info = env.step(slot)
```

The default opponent samples legal actions uniformly. To inject one, pass `opponent=callable`. It receives its own observation and a private Python random generator and returns an integer slot, including during replacements. Set `side=1` to control the other seat.

| Observation | Meaning |
|---|---|
| `observation` | 52 float32 features for the current side, including HP fractions, expected damage, accuracy and recharge |
| `roster` | Six rows × 22 float32 fields. Own roster first. Includes species, active flag, HP, stats, status, move IDs and timers |
| `action_mask` | Ten binary entries in slot order. 0–3 equipped moves, 4–5 fallback moves, 6–8 roster switches, 9 wait |

During a replacement only the vacant side's living reserves are legal. The waiting side has slot 9. Replacing costs zero battle turns; an entry effect can cause another replacement decision. Normal decision preparation and recharge resume once surviving vacancies are filled. Count normal turns separately from calls to `step`. At episode end the masks are zero. Rewards are +1, −1 or 0 from the player's perspective. The 100-turn limit reports truncation on an unresolved battle; a decisive knockout takes priority. The complete feature ordering is in the [battle specification](benchmark.md).

## Teams, seeds and historical replays

```python
from tuxemon_env import FactoryParallelEnv

arena = FactoryParallelEnv(split="test", level=100, teams={
    "player_0": [{"species": "allagon", "moves": ["strike"]}, "altie", "agnite"]
})
obs, infos = arena.reset(seed=42, options={"fixture": 0})
```

Specify three roster entries per side. The first slot leads. An omitted side uses its seeded fixture team. Explicit moves must be eligible at the selected level. Reset-time team and level overrides apply for one episode. See the [custom-team examples](../README.md#choose-teams-and-level).

For a new experiment, record the package version, environment ID, split, reset seed, fixture override if supplied, level, custom teams, player seat, policy/checkpoint and policy seeds. Record `info["roster_seed"]`, `info["battle_seed"]` and the fixture index at reset. A normal reset draws a fixture index and then a separate battle seed. Providing the fixture explicitly skips the index draw, so preserve the original reset call to replay the game. Give each learning agent and action sampler its own seed. For paired evaluation, explicitly select the same fixture and reset seed in both seat assignments.

The original research runner could draw its roster and subsequent combat randomness from one Python stream. Reproduce that convention with the historical ID:

```python
from tuxemon_env import BattleParallelEnv

arena = BattleParallelEnv()
obs, infos = arena.reset(seed=42, options={"research_seed": 42})
```

Here `fixture` and `battle_seed` in info are `None`: the engine continues the roster stream. A research seed excludes a fixture override. Matching a historical trajectory also requires its original policies, RNG consumption, teams, rules and stopping conditions. The previous 80-battle comparison matched 1,024 turns after aligning streams. Reusing the same integer through the two default reset conventions matched zero starting rosters in those 80 comparisons.

## Self-play and search

```python
from random import Random
from tuxemon_env import FactoryParallelEnv
from tuxemon_env.planning import step_sim

arena = FactoryParallelEnv(split="dev")
obs, infos = arena.reset(seed=42)
root = arena.planning_state("player_0", Random(7))
command = {f"player_{i}": root.legal_actions(i)[0] for i in (0, 1)}
child = step_sim(root, command, seed=11)
prediction = child.observation(0)
obs, rewards, terminated, truncated, infos = arena.step(command)
arena.close()
```

`planning_state` returns an independent forward model with sampled private accuracy and pending tie breaks. Both rosters are public in this format. `step_sim` returns a new snapshot; neither branch consumes the live battle RNG. Read `phase`, `done`, `score`, `level`, `legal_actions(side)` and `observation(side)` on snapshots. A planner must budget for replacement decisions. Report simulator calls separately from actual battle turns. The internal engine, evaluator-only true clones and private attributes are outside the supported agent interface.

## Which baselines to compare

For an uncomplicated control use uniform random legal actions and the one-step damage heuristic. The latter picks the largest immediate expected damage, breaking ties by slot order. When forced to switch, it uses the available matchup features. Neither fits an opponent model, trains, or searches a tree. Run the following command with the core install:

```sh
python -m tuxemon_env.factory_benchmark --seed 42
```

On 64 test fixtures with both seat assignments, the damage heuristic had 114 wins, 14 losses and zero draws (89.1%). The games consumed 1,609 normal turns and 392 replacement decisions. These are descriptive scores for this fixed panel.

The historical five-agent suite is optional. Its one-turn lookahead samples one opponent reply per candidate. Its MCTS and Decoupled UCT use the existing fixed-budget implementations with a team-HP and survival evaluator, up to 36 transitions, 12 iterations and depth two. Opponent modeling, extended horizons and cooldown bonus scoring are disabled. Frozen PPO uses a trained shared-action scorer with recharge in its observations; it is a learned research reference. If testing a recharge refinement, compare against the same planner and budget with the refinement disabled, as well as the two simple controls. [Historical reference results](benchmark.md#reference-results)

```sh
python -m pip install "tuxemon-env[benchmark]==1.0.0"
python -m tuxemon_env.reproduce --seed 42 --verify
python -m tuxemon_env.reproduce --seed 42 --full --verify
```

## Catalogue provenance and release verification

Checked **2026-12-08** against the latest stable Tuxemon release, **v0.5**, published **2026-11-15 UTC** at commit `32218080f3cbed628d1c5f1648eb01fbfcbca9f4`. The audit compared the complete parsed source records, slug sets and ordered learnsets. All 411 monster records (393 ordinary species and 18 threats) and all 274 technique records matched. The normal roster pool excludes threats. Equipping up to four moves at battle level is a separate environment rule. The combat handler port retains its independently verified September 28 source pin; the catalogue audit establishes data parity only. [Upstream release](https://github.com/Tuxemon/Tuxemon/releases/tag/v0.5) · [Machine-readable catalogue diff](catalog-v0.5.json) · [Engine validation](validation.md)

From a repository checkout with the test and benchmark extras installed, run:

```sh
python -m pytest -q
python scripts/replay_policies.py
git clone --depth 1 --branch v0.5 https://github.com/Tuxemon/Tuxemon.git upstream-v05
python -m pip install PyYAML==6.0.3
python scripts/audit_release_catalog.py upstream-v05
```

The replay fixture came from the full research engine, its trained PPO checkpoint and its MCTS implementation. On seeds 7 and 42 with both seat assignments, the installed environment reproduced both action slots and MCTS transition counts on every one of 31 turns, plus all four terminal outcomes. This checks inference and fixed-budget search on the historical rules. The Factory regression suite separately covers attack KOs, end-of-turn poison, double replacements, entry KOs, final defeat, waiting masks and planning branches.

The stable public contract comprises the documented constructors and environment IDs, reset and step signatures, action slots, observations, phase semantics, rewards, and planning methods. Incompatible rule or tensor changes receive a new environment ID. Cite the package version and environment ID together when publishing results.

Version 1.0.0 fixes the element catalogue order across filesystems. Earlier builds could draw a different element from the same seed for techniques that change type. Historical trajectories involving those techniques can therefore depend on the platform used for the original run.
