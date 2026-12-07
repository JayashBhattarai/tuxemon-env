from random import Random

import numpy as np
import pytest

from tuxemon_env import BattleEnv, BattleParallelEnv
from tuxemon_env.planning import step_sim
from tuxemon_env.session import PLAYERS, vocabulary
from tuxemon_env.tasks import full_battle


TEAM = ["allagon", "altie", "agnite"]
MIRROR = {player: TEAM for player in PLAYERS}


@pytest.mark.parametrize("level,hp", [(50, 342), (100, 642)])
def test_custom_rosters_gym_parallel_and_search_agree(level, hp):
    roster = {"player_0": [{"species": "allagon", "moves": ["strike"]}, *TEAM[1:]],
              "player_1": TEAM}
    gym = BattleEnv(side=1, opponent=lambda obs, rng: 0, level=level, teams=roster)
    arena = BattleParallelEnv(level=level, teams=roster)
    obs, info = gym.reset(seed=18)
    both, infos = arena.reset(seed=18)
    assert info == infos["player_1"] and info["level"] == level
    np.testing.assert_array_equal(obs["roster"], both["player_1"]["roster"])
    assert obs["roster"][0, 3] == hp
    assert obs["roster"][3, 10] == vocabulary()["strike"]
    assert obs["roster"][3, 12] == 0
    root = arena.planning_state("player_1", Random(19))
    actions = {p: int(np.flatnonzero(both[p]["action_mask"])[0]) for p in PLAYERS}
    assert actions["player_0"] == 0
    child = step_sim(root, actions, seed=20)
    assert root.level == child.level == level
    np.testing.assert_array_equal(root.observation(1)["roster"], obs["roster"])
    next_obs, reward, term, trunc, info = gym.step(actions["player_1"])
    observations, rewards, terms, truncs, infos = arena.step(actions)
    np.testing.assert_array_equal(observations["player_1"]["roster"], next_obs["roster"])
    assert (reward, term, trunc, info) == tuple(
        values["player_1"] for values in (rewards, terms, truncs, infos))


def test_partial_override_preserves_fixture_and_only_lasts_one_episode():
    env = BattleParallelEnv()
    def reset(**options):
        obs, _ = env.reset(seed=42, options={"fixture": 1, **options})
        return obs["player_0"]["roster"]
    default = reset()
    high = reset(level=100)
    custom = reset(level=100, teams={"player_0": TEAM})
    np.testing.assert_array_equal(default[:, 0], high[:, 0])
    assert np.all(high[:, 3] > default[:, 3])
    np.testing.assert_array_equal(custom[3:], high[3:])
    np.testing.assert_array_equal(custom[:3, 0], [vocabulary()[s] for s in TEAM])
    np.testing.assert_array_equal(reset(), default)


def test_locked_move_and_default_level_100_learnset():
    env = BattleEnv(teams=MIRROR)
    teams = {"player_0": [{"species": "allagon", "moves": ["shadow_blast"]}, *TEAM[1:]]}
    with pytest.raises(ValueError, match="shadow_blast.*level 50"):
        env.reset(options={"teams": teams})
    obs, _ = env.reset(options={"teams": teams, "level": 100})
    assert obs["roster"][0, 10] == vocabulary()["shadow_blast"]
    obs, _ = env.reset(options={"level": 100})
    assert obs["roster"][0, 16] == vocabulary()["shadow_blast"]
    obs, _ = env.reset(seed=5, options={"teams": None})
    expected, _ = BattleEnv().reset(seed=5)
    np.testing.assert_array_equal(obs["roster"], expected["roster"])


@pytest.mark.parametrize("options", [
    {"level": 75}, {"level": True}, {"teams": {"player_2": TEAM}},
    {"teams": {"player_1": TEAM[:2]}}, {"teams": {"player_0": ["missing", *TEAM[1:]]}},
    {"teams": {"player_0": [{"species": "allagon", "moves": []}, *TEAM[1:]]}},
    {"teams": {"player_0": [{"species": "allagon", "moves": ["strike", "strike"]}, *TEAM[1:]]}},
])
def test_reject_invalid_format(options):
    with pytest.raises(ValueError):
        BattleEnv().reset(seed=42, options=options)


def test_full_match_with_a_custom_level_100_search_agent():
    def policy(obs, side, rng, planning_root):
        root = planning_root()
        assert root.level == 100
        return int(np.flatnonzero(obs["action_mask"])[0]), 0
    score, turns, *_ = full_battle(30, 40, (policy, "damage_heuristic"), level=100, teams=MIRROR)
    assert score in (-1, 0, 1) and 1 <= turns <= 100
