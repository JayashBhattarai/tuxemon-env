import random

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test

from tuxemon_env import FactoryEnv, FactoryParallelEnv
from tuxemon_env.agents import choose
from tuxemon_env.planning import step_sim


def boundary(double=False):
    arena = FactoryParallelEnv()
    arena.reset(seed=42)
    battle = arena._session.battle
    for active in battle.active_monsters[:2 if double else 1]:
        active.current_hp = 1
        active.model.element = ["normal"]
        battle.apply_condition(active.model, "poison")
    battle.execute_turn(None, None)
    assert arena._infos()["player_0"]["phase"] == "replacement"
    return arena


@pytest.mark.parametrize("double", [True, False])
def test_end_of_turn_replacement(double):
    arena = boundary(double)
    root = arena.planning_state("player_0", random.Random(1))
    assert root.phase == "replacement"
    assert root.legal_actions(0) == (7, 8)
    assert root.legal_actions(1) == ((7, 8) if double else (9,))
    cmd = {"player_0": 8, "player_1": 7 if double else 9}
    turn = arena._session.battle.turn
    rng = arena._session.stream.getstate()
    with pytest.raises(ValueError):
        arena.step({**cmd, "player_1": 0})
    child = step_sim(root, cmd, seed=12)
    assert child.phase == "turn" and root.phase == "replacement"
    assert rng == arena._session.stream.getstate()
    obs, rewards, _, _, infos = arena.step(dict(reversed(list(cmd.items()))))
    assert arena._session.battle.turn == turn
    assert rewards["player_0"] == 0 and infos["player_1"]["phase"] == "turn"
    assert obs["player_0"]["roster"][2, 1] == 1
    if double:
        assert obs["player_1"]["roster"][1, 1] == 1
    else:
        assert obs["player_1"]["roster"][0, 1] == 1


def test_entry_ko_requests_another_choice():
    arena = boundary()
    battle = arena._session.battle
    reserve = battle.team1.monsters[1]
    reserve.hp = 1
    battle.apply_condition(reserve, "spiky")
    obs, _, _, _, infos = arena.step({"player_0": 7, "player_1": 9})
    assert infos["player_0"]["phase"] == "replacement"
    assert np.flatnonzero(obs["player_0"]["action_mask"]).tolist() == [8]
    assert np.flatnonzero(obs["player_1"]["action_mask"]).tolist() == [9]
    arena.step({"player_0": 8, "player_1": 9})
    assert battle.turn == 2


def test_attack_ko_preserves_surviving_active():
    arena = FactoryParallelEnv(teams={
        p: [{"species": "allagon", "moves": ["strike"]}, "altie", "agnite"]
        for p in ("player_0", "player_1")
    })
    arena.reset(seed=42)
    battle = arena._session.battle
    battle.right_player.monsters[0].current_hp = 1
    battle.set_tech_hit(battle.active_monsters[0], 0.0)
    obs, _, _, _, info = arena.step({"player_0": 0, "player_1": 0})
    assert info["player_1"]["phase"] == "replacement"
    assert np.flatnonzero(obs["player_1"]["action_mask"]).tolist() == [7, 8]
    assert np.flatnonzero(obs["player_0"]["action_mask"]).tolist() == [9]


def test_final_entry_ko_ends_episode():
    arena = boundary()
    battle = arena._session.battle
    for reserve in battle.team1.monsters[1:]:
        reserve.hp = 1
        battle.apply_condition(reserve, "spiky")
    arena.step({"player_0": 7, "player_1": 9})
    obs, rewards, term, trunc, info = arena.step({"player_0": 8, "player_1": 9})
    assert (rewards["player_0"], term["player_0"], trunc["player_0"]) == (-1, True, False)
    assert info["player_0"]["phase"] == "finished"
    assert not obs["player_0"]["action_mask"].any()


def test_public_factory_interfaces():
    check_env(FactoryEnv(), skip_render_check=True)
    parallel_api_test(FactoryParallelEnv(), num_cycles=40)
    with gym.make("tuxemon_env:TuxemonFactory-v1") as env:
        obs, info = env.reset(seed=42)
        rng = random.Random(13)
        phases = set()
        while info["phase"] != "finished":
            phases.add(info["phase"])
            slot, _ = choose("random", obs, 0, rng)
            obs, _, _, _, info = env.step(slot)
        assert phases == {"turn", "replacement"}
        assert not obs["action_mask"].any()


def test_published_factory_controls():
    from tuxemon_env.factory_benchmark import run

    assert run(42) == dict(wins=114, losses=14, draws=0, turns=1609, replacements=392)
