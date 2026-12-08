# Tuxemon Env

A headless Tuxemon battle environment for reinforcement learning and search. Each player controls a team of three with one active monster. Both choose a command before the turn resolves. Techniques recharge while their user is active, and switching to the bench pauses their timers.

Use `tuxemon_env:TuxemonFactory-v1` for Battle Factory singles with player-selected replacements (勝ち抜き). Use `tuxemon_env:TuxemonBattle-v0` to reproduce the historical automatic-replacement benchmark. The [environment guide](https://github.com/JayashBhattarai/tuxemon-env/blob/v1.0.0/docs/guide.md) covers both APIs, seeded research replays, search, and baseline selection. The game and its data come from [Tuxemon](https://github.com/Tuxemon/Tuxemon).

## Install

Install the environment from PyPI using Python 3.10.

```bash
pip install tuxemon-env
```

The package includes the engine and game data. You can run battles on CPU without a graphical Tuxemon installation, a server, or a deep learning framework.

## Watch a battle in your terminal

Save the standalone [play_tuxemon.py](https://raw.githubusercontent.com/JayashBhattarai/tuxemon-env/main/examples/play_tuxemon.py) in any folder. From that folder, run it with the same Python environment:

```bash
python play_tuxemon.py --seed 42
python play_tuxemon.py --factory --seed 42
```

Two random agents play a level-50 3v3 battle. Each turn shows your selected move or switch and both teams’ HP. An asterisk marks the active monster. The final line reports the outcome, turn count, and reward. Change the seed for a different battle.

## Play an episode with Gymnasium

`BattleEnv` controls one side and supplies a legal random opponent by default. The example plays one complete episode. To train an agent, replace the sampled action with your policy's choice and use the returned reward and termination flags in your training loop.

```python
import gymnasium as gym

env = gym.make("tuxemon_env:TuxemonBattle-v0", split="train")
obs, info = env.reset(seed=42)
while True:
    action = env.action_space.sample(mask=obs["action_mask"])
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
env.close()
```

The observation contains a 52-value feature vector, a six-row open-roster tensor with equipped moves and recharge timers, and a ten-slot legal-action mask. Wins return +1, losses return −1, and draws and intermediate turns return 0. Use `BattleEnv(opponent=my_policy)` to supply a callable that receives the opponent's observation and a private random-number generator and returns a legal slot. For held-out evaluation, select `split="dev"` or `split="test"`. [Observation fields, actions and rules](docs/benchmark.md)

## Choose teams and level

Both environments default to seeded random 3v3 singles at level 50. Pass `level=100` to use level-100 stats and learnsets. The same level applies to all six monsters. To fix a matchup, give either or both players three species in order; the first is the lead. Use a species slug for its default moves or supply one to four distinct level-eligible technique slugs in slot order.

```python
from tuxemon_env import BattleEnv, BattleParallelEnv

teams = {
    "player_0": [{"species": "allagon", "moves": ["strike", "shadow_blast"]}, "altie", "agnite"],
    "player_1": ["aardart", "ampystoma", "abesnaki"],
}
env = BattleEnv(level=100, teams=teams)
obs, info = env.reset(seed=42)
arena = BattleParallelEnv(level=100, teams=teams)
observations, infos = arena.reset(seed=42)
```

Omit a player to use its original seeded fixture team. You can also override `teams` and `level` for a single episode via `reset(options={...})`. The next ordinary reset restores the constructor settings; `{"teams": None}` requests random teams for that episode. The roster mapping uses absolute player IDs even when the Gymnasium agent controls side 1. See the bundled [species and learnsets](tuxemon_env_engine/data/raw/tuxemon_data.json).

## Simulate a move before committing it

`BattleParallelEnv` exposes both sides through PettingZoo. Use it for self-play or for planners that need a forward model. Here a one-turn lookahead agent tries every legal command against one sampled opposing reply and picks the command that leaves the opponent with the least remaining team HP. The live opponent then submits its own command.

```python
from random import Random

from tuxemon_env import BattleParallelEnv
from tuxemon_env.planning import step_sim

arena = BattleParallelEnv(split="dev")
obs, info = arena.reset(seed=42)
rng = Random(7)
root = arena.planning_state("player_0", rng)
predicted_reply = rng.choice(root.legal_actions(1))

def opponent_hp_after(slot):
    joint = {"player_0": slot, "player_1": predicted_reply}
    child = step_sim(root, joint, seed=19)
    return child.observation(0)["roster"][3:, 2].sum()

choice = min(root.legal_actions(0), key=opponent_hp_after)
opponent_choice = arena.action_space("player_1").sample(mask=obs["player_1"]["action_mask"])
obs, rewards, terminated, truncated, infos = arena.step(
    {"player_0": choice, "player_1": opponent_choice}
)
arena.close()
```

Branches use independent hidden chance and leave the live battle untouched. For deeper search, branch again from a child while `child.done` is false. For self-play, ask each policy for a legal action using its own observation and submit both in the same `arena.step` call.

## Optional benchmark

To compare against the five reference agents, install the benchmark extra. It adds PyTorch for the bundled frozen PPO policy.

```bash
python -m pip install "tuxemon-env[benchmark]"
python -m tuxemon_env.reproduce --seed 42 --verify
```

The smoke suite runs 40 side-swapped games and evaluates six recharge positions. Add `--full` for the 160-game reference panel. The verifier checks game outcomes, lengths, search transition counts and puzzle scores. [Reference results](docs/benchmark.md#reference-results) · [Local verification](docs/validation.md) · [Credits](NOTICE.md) · [Citation](CITATION.cff)
