import random
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test

from tuxemon_env.envs import BattleEnv, BattleParallelEnv
from tuxemon_env.planning import step_sim
from tuxemon_env.session import PLAYERS, splits
from tuxemon_env.tasks import replay_intervention


def first_actions(obs):
    return {p: int(np.flatnonzero(obs[p]["action_mask"])[0]) for p in PLAYERS}


def same(a, b):
    for p in PLAYERS:
        for k in a[p]:
            np.testing.assert_array_equal(a[p][k], b[p][k])


def test_standard_interfaces():
    check_env(BattleEnv(), skip_render_check=True)
    parallel_api_test(BattleParallelEnv(), num_cycles=32)


def test_registered_environment():
    import gymnasium as gym

    with gym.make("tuxemon_env:TuxemonBattle-v0", level=100) as env:
        obs, info = env.reset(seed=42)
        assert info["level"] == 100
        _, _, _, _, info = env.step(env.action_space.sample(mask=obs["action_mask"]))
        assert info["level"] == 100


def test_crossplay_branch_isolation_and_order():
    left, right = BattleParallelEnv(), BattleParallelEnv()
    a, _ = left.reset(seed=42)
    b, _ = right.reset(seed=42)
    external = random.getstate()
    while left.agents:
        same(a, b)
        cmds = first_actions(a)
        root = left.planning_state(PLAYERS[0], random.Random(97))
        for i, p in enumerate(PLAYERS):
            assert tuple(np.flatnonzero(a[p]["action_mask"])) == root.legal_actions(i)
        x, y = step_sim(root, cmds, 15), step_sim(root, cmds, 15)
        for i in (0, 1):
            for key, value in x.observation(i).items():
                np.testing.assert_array_equal(value, y.observation(i)[key])
        a, *lt = left.step(cmds)
        b, *rt = right.step(dict(reversed(list(cmds.items()))))
        assert lt == rt
    same(a, b)
    assert all(not a[p]["action_mask"].any() for p in PLAYERS)
    assert external == random.getstate()


def test_illegal_second_action_is_atomic():
    env = BattleParallelEnv()
    obs, _ = env.reset(seed=22)
    cmds = first_actions(obs)
    cmds[PLAYERS[1]] = 10
    before = env._session.stream.getstate()
    with pytest.raises(ValueError):
        env.step(cmds)
    same(env._observations(), obs)
    assert before == env._session.stream.getstate()


def test_private_accuracy_is_resampled():
    env = BattleParallelEnv()
    obs, _ = env.reset(seed=22)
    a = env.planning_state(PLAYERS[0], random.Random(3))
    for monster in env._session.battle.active_monsters:
        env._session.battle.set_tech_hit(monster, 0.123)
    b = env.planning_state(PLAYERS[0], random.Random(3))
    assert list(a._battle.hit_chances.values()) == list(b._battle.hit_chances.values())
    assert all(value != 0.123 for value in b._battle.hit_chances.values())
    same(obs, env._observations())


def test_gym_opponent_gets_own_view_and_timeout():
    received = []
    def opponent(obs, rng):
        received.append(obs["roster"].copy())
        return int(np.flatnonzero(obs["action_mask"])[0])
    env = BattleEnv(opponent=opponent, side=1)
    obs, _ = env.reset(seed=6)
    env.parallel._session.turn_cap = 1
    _, reward, terminated, truncated, _ = env.step(int(np.flatnonzero(obs["action_mask"])[0]))
    np.testing.assert_equal(received[0][:3], obs["roster"][3:])
    assert (reward, terminated, truncated) == (0, False, True)


def test_counterfactual_preserves_live_episode():
    env = BattleParallelEnv()
    obs, _ = env.reset(seed=17)
    cmds = first_actions(obs)
    values = replay_intervention(env._session, [cmds, cmds], ("damage_heuristic",)*2, 29)
    assert values[0] == values[1]
    same(obs, env._observations())


def test_frozen_pools_disjoint():
    all_seeds = sum(splits().values(), [])
    assert len(set(all_seeds)) == len(all_seeds)


def test_bundled_artifacts_match_reference_hashes():
    import hashlib
    import json
    from tuxemon_env.session import ASSETS
    for name, digest in json.loads((ASSETS / "checksums.json").read_text()).items():
        data = (ASSETS / name).read_bytes()
        if not name.endswith(".pt"):
            data = data.replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == digest

