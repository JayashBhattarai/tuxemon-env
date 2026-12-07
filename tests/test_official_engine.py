"""Numerical and lifecycle regressions for the pinned headless battle engine."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import unittest
from unittest.mock import patch

from tuxemon_env_engine.engine.adapters import Monster as Host, Technique, Status
from tuxemon_env_engine.engine.battle import BattleSimulator
from tuxemon_env_engine.engine.context import ACTIVE_SESSION, catalogue
from tuxemon_env_engine.engine.schema import EffectPhase
from tuxemon_env_engine.engine.upstream.action_queue import EnqueuedAction
from tuxemon_env_engine.engine.upstream.cooldown import Cooldown
from tuxemon_env_engine.engine.upstream.formula import speed_monster
from tuxemon_env_engine.models.base_models import Monster, Move
from tuxemon_env_engine.models.enums import StatusCondition
from tuxemon_env_engine.models.team import Team
from tuxemon_env_engine.strategies.base import BaseAI
from tuxemon_env_engine.utils.sample_data import create_move_from_data


def fixture(*, hp=1000, hour=12, indoors=False):
    def monster(name):
        return Monster(name, hp, hp, 100, 100, 100, 100, 100, ["normal"], [])

    a = Team([monster(f"A{i}") for i in range(3)], "A")
    b = Team([monster(f"B{i}") for i in range(3)], "B")
    return BattleSimulator(a, b, hour=hour, indoors=indoors)


def synthetic(
    effects, *, power=1, accuracy=100, potency=1, healing=0, category="melee", recharge=0
):
    return Move(
        "fixture",
        power,
        "normal",
        accuracy,
        category,
        effects=effects,
        potency=potency,
        healing_power=healing,
        recharge=recharge,
    )


def use(battle, move, *, hit=0.0, target=None):
    actor = Host(battle.team1.monsters[0])
    target = Host(target or battle.team2.monsters[0])
    battle.set_tech_hit(actor, hit)
    token = ACTIVE_SESSION.set(battle.session)
    try:
        return Technique(move).use(battle.session, actor, target)
    finally:
        ACTIVE_SESSION.reset(token)


class OfficialEngineTests(unittest.TestCase):
    def setUp(self):
        random.seed(12)

    def test_vendored_files_match_pinned_manifest(self):
        root = Path(__file__).resolve().parents[1] / "tuxemon_env_engine/engine/upstream"
        manifest = json.loads((root / "manifest.json").read_text())
        self.assertEqual(len(manifest["effects"]), 54)
        for path, record in manifest["files"].items():
            with self.subTest(path=path):
                self.assertEqual(
                    hashlib.sha256((root / path).read_bytes().replace(b"tuxemon_env_engine.", b"battling_simulator.")).hexdigest(), record["output_sha256"]
                )

    def test_every_technique_dispatches_in_hit_and_miss_scenarios(self):
        records = catalogue("techniques.json")["techniques"]
        self.assertEqual(len(records), 274)
        for row in records:
            for hit in (0.0, 1.1):
                with self.subTest(move=row["slug"], hit=hit):
                    battle = fixture()
                    for mon in battle.team1.monsters + battle.team2.monsters:
                        mon.hp = 500
                    move = create_move_from_data(row)
                    battle.team1.monsters[0].moves = [move]
                    # System swap selects a living bench member, not the opponent.
                    target = battle.team1.monsters[1] if row["slug"] == "swap" else None
                    with patch("random.random", return_value=0.0 if hit == 0 else 0.999):
                        result = use(battle, move, hit=hit, target=target)
                    self.assertIsInstance(result.success, bool)
                    self.assertEqual(move.attempts, 1)
                    self.assertTrue(
                        all(
                            0 <= m.hp <= m.max_hp
                            for m in battle.team1.monsters + battle.team2.monsters
                        )
                    )

    def test_every_status_dispatches_all_battle_phases(self):
        phases = [
            EffectPhase.ON_START,
            EffectPhase.ON_DECISION,
            EffectPhase.PRE_CHECKING,
            EffectPhase.PERFORM_TECH,
            EffectPhase.PERFORM_STATUS,
            EffectPhase.CHECK_PARTY_HP,
            EffectPhase.SWAP_MONSTER,
            EffectPhase.ON_END,
        ]
        statuses = catalogue("rules.json")["statuses"]
        self.assertEqual(len(statuses), 35)
        for row in statuses:
            for phase in phases:
                with self.subTest(status=row["slug"], phase=phase):
                    battle = fixture()
                    host, enemy = Host(battle.team1.monsters[0]), Host(battle.team2.monsters[0])
                    host.current_hp = enemy.current_hp = 500
                    host.model.moves = [Technique.create("ram").model]
                    status = Status.create(row["slug"], host)
                    status.set_linked_monster(enemy)
                    host.status.add_status(status)
                    battle.set_variable("action_tech", "ram")
                    token = ACTIVE_SESSION.set(battle.session)
                    try:
                        result = status.use(battle.session, phase)
                    finally:
                        ACTIVE_SESSION.reset(token)
                    self.assertIsInstance(result.success, bool)
                    self.assertTrue(0 <= host.current_hp <= host.hp)

    def test_recharge_blocks_repeat_and_miss_triggers_it(self):
        battle = fixture()
        actor = battle.team1.monsters[0]
        move = synthetic([{"type": "damage"}], accuracy=0, recharge=2)
        actor.moves = [move]
        battle.set_tech_hit(Host(actor), 0.5)
        battle.execute_turn(move, None)
        self.assertEqual(battle.team2.monsters[0].hp, 1000)
        self.assertEqual(move.cooldown.remaining, 1)  # next decision already prepared
        with self.assertRaisesRegex(ValueError, "recharging"):
            battle.execute_turn(move, None)
        battle.execute_turn(None, None)
        self.assertEqual(move.cooldown.remaining, 0)
        self.assertIn(move, actor.available_moves)

    def test_dreamwalk_requires_sleeping_target_not_user(self):
        battle = fixture()
        actor, target = battle.team1.monsters[0], battle.team2.monsters[0]
        move = Technique.create("dreamwalk").model
        actor.moves = [move]
        self.assertNotIn(move, actor.available_moves)
        battle.apply_condition(actor, "noddingoff")
        self.assertNotIn(move, actor.available_moves)
        Host(actor).status.clear_status(battle.session)
        battle.apply_condition(target, "noddingoff")
        self.assertIn(move, actor.available_moves)
        battle.set_tech_hit(Host(actor), 0)
        battle.execute_turn(move, None)
        self.assertEqual(move.attempts, 1)
        self.assertLess(target.hp, 1000)

    def test_restoring_stranded_state_updates_policy_models(self):
        battle = fixture()
        actor = battle.team1.monsters[0]
        actor.moves = [Technique.create("ram").model]
        actor.is_charging = actor.out_of_range = True
        actor.locked_turns_left = 2
        self.assertEqual(actor.available_moves, [])
        battle.restore_stranded_monsters()
        self.assertFalse(actor.is_charging or actor.out_of_range or actor.locked_turns_left)
        self.assertEqual(actor.available_moves, actor.moves)

    def test_hp_conditions_use_ratio_and_operator_aliases(self):
        from tuxemon_env_engine.engine.adapters import conditions_pass

        battle = fixture()
        host = Host(battle.team1.monsters[0])
        host.current_hp = 400
        for operation in ("<", "less_than"):
            condition = [{"type": "current_hp", "parameters": [operation, "0.5"], "operator": "is"}]
            self.assertTrue(conditions_pass(condition, host))
            condition[0]["operator"] = "not"
            self.assertFalse(conditions_pass(condition, host))

    def test_bench_cooldowns_pause_and_fallback_is_available(self):
        battle = fixture()
        actor, bench = battle.team1.monsters[:2]
        actor.moves = [synthetic([{"type": "damage"}], recharge=3)]
        actor.fallback_moves = [Technique.create("struggle").model]
        bench.moves = [synthetic([{"type": "damage"}], recharge=3)]
        bench.moves[0].cooldown.remaining = 3
        battle.execute_turn(actor.moves[0], None)
        self.assertEqual(bench.moves[0].cooldown.remaining, 3)
        self.assertEqual([m.slug for m in actor.available_moves], ["struggle"])
        battle.execute_turn(1, None)
        self.assertEqual(actor.moves[0].cooldown.remaining, 2)
        self.assertEqual(bench.moves[0].cooldown.remaining, 2)

    def test_official_cooldown_controls(self):
        cooldown = Cooldown(4)
        cooldown.shield = True
        cooldown.trigger()
        self.assertEqual(cooldown.remaining, 0)
        cooldown.trigger()
        cooldown.frozen_turns = 1
        cooldown.tick()
        self.assertEqual(cooldown.remaining, 4)
        cooldown.haste_turns = 1
        cooldown.tick()
        self.assertEqual(cooldown.remaining, 2)
        cooldown.locked = True
        cooldown.reset()
        self.assertEqual(cooldown.remaining, 2)
        cooldown.locked = False
        cooldown.multiplier = 0.5
        cooldown.tick()
        self.assertEqual(cooldown.remaining, 2)  # int(1 * 0.5), as upstream

    def test_technique_speed_and_dodge_determine_order(self):
        battle = fixture(hp=1)
        a, b = battle.team1.monsters[0], battle.team2.monsters[0]
        a.speed, b.speed = 80, 100
        fast = synthetic([{"type": "damage"}])
        fast.speed = "very_fast"
        slow = synthetic([{"type": "damage"}])
        a.moves, b.moves = [fast], [slow]
        self.assertEqual(speed_monster(Host(a), Technique(fast)), 121)
        battle.execute_turn(fast, slow)
        self.assertEqual(a.hp, 1)
        self.assertEqual(b.hp, 0)

    def test_status_replacement_cancellation_and_stat_withdrawal(self):
        battle = fixture()
        actor = battle.team1.monsters[0]
        actor.apply_stat_change("armour", 1)
        battle.apply_condition(actor, "hardshell")
        self.assertEqual(actor.get_effective_stat("armour"), 200)  # stage 150 + flat 50
        result = battle.apply_condition(actor, "poison")
        self.assertFalse(result.applied)  # hard shell cancels the incoming negative
        self.assertEqual(actor.status, StatusCondition.NONE)
        self.assertEqual(actor.get_effective_stat("armour"), 150)
        battle.apply_condition(actor, "poison")
        self.assertEqual(actor.status, StatusCondition.POISON)

    def test_stacking_refreshes_without_reapplying_flat_bonus(self):
        battle = fixture()
        actor = battle.team1.monsters[0]
        battle.apply_condition(actor, "focused")
        for _ in range(8):
            battle.apply_condition(actor, "focused")
        self.assertEqual(actor.get_effective_stat("dodge"), 150)
        self.assertEqual(Host(actor).status.current_status.lifecycle.stack_level, 5)

    def test_chargedup_applies_to_one_action_then_exhaustion_clears(self):
        battle = fixture()
        actor, target = battle.team1.monsters[0], battle.team2.monsters[0]
        move = synthetic([{"type": "damage"}])
        actor.moves = [move]
        battle.apply_condition(actor, "chargedup")
        battle.execute_turn(move, None)
        self.assertEqual(target.hp, 886)
        self.assertEqual(actor.status, StatusCondition.EXHAUSTED)
        battle.execute_turn(move, None)
        self.assertEqual(target.hp, 858)
        self.assertEqual(actor.status, StatusCondition.NONE)

    def test_self_granted_status_survives_the_granting_action(self):
        battle = fixture()
        actor = battle.team1.monsters[0]
        move = synthetic([{"type": "give", "parameters": ["chargedup", "own_monster"]}])
        actor.moves = [move]
        battle.execute_turn(move, None)
        self.assertEqual(actor.status, StatusCondition.CHARGEDUP)
        self.assertEqual(actor.get_effective_stat("melee"), 200)

    def test_poison_type_immunity_and_burn_frost_multiplier(self):
        for slug, types, expected in [
            ("poison", ["venom"], 1000),
            ("burn", ["fire", "frost"], 1000),
            ("burn", ["frost"], 750),
            ("poison", ["normal"], 875),
        ]:
            with self.subTest(slug=slug, types=types):
                battle = fixture()
                actor = battle.team1.monsters[0]
                actor.element = types
                battle.apply_condition(actor, slug)
                battle.execute_turn(None, None)
                self.assertEqual(actor.hp, expected)
                if expected == 1000:
                    self.assertEqual(actor.status, StatusCondition.NONE)

    def test_diehard_survives_lethal_damage_once(self):
        battle = fixture()
        actor, enemy = battle.team1.monsters[0], battle.team2.monsters[0]
        actor.hp = 20
        move = synthetic([{"type": "damage"}])
        enemy.moves = [move]
        battle.apply_condition(actor, "diehard")
        self.assertEqual(actor.hp, 20)  # granting it does not set HP to one
        battle.execute_turn(None, move)
        self.assertEqual(actor.hp, 1)
        self.assertEqual(actor.status, StatusCondition.NONE)
        battle.execute_turn(None, move)
        self.assertEqual(actor.hp, 0)

    def test_defeat_preserves_status_and_boost_until_battle_cleanup(self):
        # Differential regression: official CombatState does not apply "faint"
        # during a round. Monster.end_combat performs that later.
        battle = fixture()
        actor, enemy = battle.team1.monsters[0], battle.team2.monsters[0]
        actor.hp = 1
        battle.apply_condition(actor, "slow")
        status = Host(actor).status.current_status
        attack = synthetic([{"type": "damage"}])
        enemy.moves = [attack]
        battle.execute_turn(None, attack)
        self.assertEqual(actor.hp, 0)
        self.assertIs(Host(actor).status.current_status, status)
        self.assertEqual(actor.get_effective_stat("speed"), 50)
        self.assertEqual(battle.team1.active_monster_index, 1)

    def test_status_overrides_do_not_replace_a_voluntary_switch(self):
        for status in ("noddingoff", "confused", "wild"):
            with self.subTest(status=status):
                battle = fixture()
                actor, enemy = battle.team1.monsters[0], battle.team2.monsters[0]
                battle.apply_condition(actor, status)
                attack = synthetic([{"type": "damage"}])
                enemy.moves = [attack]
                with patch("random.random", return_value=0):
                    battle.execute_turn(1, attack)
                self.assertEqual(battle.team1.active_monster_index, 1)
                self.assertEqual(actor.hp, 1000)
                self.assertLess(battle.team1.monsters[1].hp, 1000)
                self.assertEqual(battle.effect_results[0][1], "swap")

    def test_sleep_blocks_and_wakes_after_the_skipped_action(self):
        battle = fixture()
        actor, enemy = battle.team1.monsters[0], battle.team2.monsters[0]
        move = synthetic([{"type": "damage"}])
        actor.moves = [move]
        battle.apply_condition(actor, "noddingoff")
        with patch("random.random", return_value=0.9):
            battle.execute_turn(move, None)
            self.assertEqual(actor.status, StatusCondition.NODDINGOFF)
            battle.execute_turn(move, None)
        self.assertEqual(actor.status, StatusCondition.NONE)
        self.assertEqual(enemy.hp, 1000)

    def test_grabbed_reduces_move_power_then_resets_on_removal(self):
        battle = fixture()
        actor = battle.team1.monsters[0]
        move = synthetic([{"type": "damage"}], power=2, category="ranged")
        actor.moves = [move]
        battle.apply_condition(actor, "grabbed", battle.team2.monsters[0])
        battle.execute_turn(None, None)
        self.assertEqual((move.power, move.potency), (1, 0.5))
        Host(actor).status.clear_status(battle.session)
        self.assertEqual((move.power, move.potency), (2, 1))

    def test_bonded_status_removed_when_either_side_switches(self):
        battle = fixture()
        a, b = battle.team1.monsters[0], battle.team2.monsters[0]
        battle.apply_condition(b, "lifeleech", a)
        battle.execute_turn(1, None)
        self.assertEqual(b.status, StatusCondition.NONE)

    def test_healing_uses_official_coefficient_and_level(self):
        battle = fixture()
        actor = battle.team1.monsters[0]
        actor.hp = 400
        move = synthetic([{"type": "healing", "parameters": ["own_monster"]}], healing=2)
        use(battle, move)
        self.assertEqual(actor.hp, 507)  # 7 + 50 * 2

    def test_proportional_effects_use_official_reference_monster(self):
        battle = fixture()
        actor, target = battle.team1.monsters[0], battle.team2.monsters[0]
        actor.max_hp, actor.hp, target.hp = 500, 100, 300
        use(battle, synthetic([{"type": "prop_healing", "parameters": ["enemy_monster", "0.5"]}]))
        self.assertEqual(target.hp, 550)  # user's maximum, not target's maximum
        use(battle, synthetic([{"type": "prop_damage", "parameters": ["own_monster", "0.05"]}]))
        self.assertEqual(actor.hp, 50)  # target's maximum

    def test_splash_deals_partial_damage_on_a_miss(self):
        battle = fixture()
        result = use(battle, synthetic([{"type": "splash", "parameters": ["8"]}]), hit=1.1)
        self.assertEqual(result.damage, 7)
        self.assertEqual(battle.team2.monsters[0].hp, 993)

    def test_multiattack_rerolls_and_stops_at_first_miss(self):
        battle = fixture()
        move = synthetic([{"type": "multiattack", "parameters": ["3"]}], accuracy=75)
        with patch("random.random", side_effect=[0.1, 0.2, 0.9]):
            result = use(battle, move)
        self.assertEqual(result.damage, 114)
        self.assertEqual(battle.team2.monsters[0].hp, 886)

    def test_accuracy_shared_by_damage_and_status_but_potency_is_separate(self):
        battle = fixture()
        move = synthetic(
            [{"type": "damage"}, {"type": "give", "parameters": ["poison", "enemy_monster"]}],
            accuracy=75,
            potency=0.2,
        )
        with patch("random.random", return_value=0.1):
            result = use(battle, move, hit=0.9)
        self.assertFalse(result.success)
        self.assertEqual(battle.team2.monsters[0].hp, 1000)
        self.assertIsNone(Host(battle.team2.monsters[0]).status.current_status)
        with patch("random.random", return_value=0.9):
            use(battle, move, hit=0.1)
        self.assertEqual(battle.team2.monsters[0].hp, 943)
        self.assertIsNone(Host(battle.team2.monsters[0]).status.current_status)

    def test_team_targets_do_not_include_bench_in_singles(self):
        battle = fixture()
        move = synthetic([{"type": "give", "parameters": ["burn", "enemy_team"]}])
        with patch("random.random", return_value=0):
            use(battle, move)
        self.assertIsNotNone(Host(battle.team2.monsters[0]).status.current_status)
        self.assertTrue(
            all(Host(m).status.current_status is None for m in battle.team2.monsters[1:])
        )

    def test_type_change_copy_and_reset(self):
        battle = fixture()
        target = battle.team2.monsters[0]
        use(battle, synthetic([{"type": "switch", "parameters": ["enemy_monster", "fire"]}]))
        self.assertEqual(target.element, ["fire"])
        copy = synthetic(
            [{"type": "move_type", "parameters": ["enemy_monster"]}, {"type": "damage"}]
        )
        use(battle, copy)
        self.assertEqual(copy.elements, ["fire"])
        use(battle, synthetic([{"type": "reverse", "parameters": ["enemy_team"]}]))
        self.assertEqual(target.element, ["normal"])

    def test_hp_share_swap_and_sacrifice(self):
        battle = fixture()
        a, b = battle.team1.monsters[0], battle.team2.monsters[0]
        a.hp, b.hp = 100, 500
        use(battle, synthetic([{"type": "life_share", "parameters": ["target_to_user", "simple"]}]))
        self.assertEqual((a.hp, b.hp), (300, 300))
        a.hp = 100
        use(battle, synthetic([{"type": "life_swap"}]))
        self.assertEqual((a.hp, b.hp), (300, 100))
        use(battle, synthetic([{"type": "sacrifice", "parameters": ["0.25"]}]))
        self.assertEqual((a.hp, b.hp), (0, 25))

    def test_reflective_status_handler_branches_use_last_targeted_action(self):
        for slug, category, damage in [
            ("feedback", "ranged", 125),
            ("prickly", "touch", 125),
            ("elementalshield", "special", 62),
            ("retaliate", "melee", 57),
            ("revenge", "melee", 57),
        ]:
            with self.subTest(status=slug):
                battle = fixture()
                host, attacker = Host(battle.team1.monsters[0]), Host(battle.team2.monsters[0])
                host.current_hp = 500
                move = synthetic([{"type": "damage"}], category=category)
                move.hit = True
                battle.action_queue.enqueue(
                    EnqueuedAction(attacker, Technique(move), host), battle.turn
                )
                status = Status.create(slug, host)
                status.use(battle.session, EffectPhase.PERFORM_STATUS)
                self.assertEqual(attacker.current_hp, 1000 - damage)
                self.assertEqual(host.current_hp, 557 if slug == "revenge" else 500)

    def test_upstream_queue_removes_consumed_history(self):
        battle = fixture()
        actor, target = Host(battle.team1.monsters[0]), Host(battle.team2.monsters[0])
        battle.enqueue_action(actor, Technique.create("ram"), target)
        battle.action_queue.pop()
        self.assertIsNone(battle.action_queue.get_last_action(battle.turn, target, "target"))

    def test_disappear_schedules_return_and_cancels_when_target_faints(self):
        battle = fixture()
        a, b = battle.team1.monsters[0], battle.team2.monsters[0]
        vanish = synthetic([{"type": "disappear", "parameters": ["hawk"]}])
        a.moves = [vanish]
        battle.execute_turn(vanish, None)
        self.assertTrue(a.out_of_range)
        self.assertEqual(a.available_moves, [])
        battle.execute_turn(None, None)
        self.assertFalse(a.out_of_range)
        self.assertLess(b.hp, 1000)
        battle.execute_turn(vanish, None)
        b.hp = 0
        b.update_state()
        battle._check_party_hp()
        battle.action_queue.autoclean_pending()
        battle.restore_stranded_monsters()
        self.assertFalse(a.out_of_range)

    def test_out_of_range_target_skips_damage_but_appear_restores_user(self):
        battle = fixture()
        a, b = battle.team1.monsters[0], battle.team2.monsters[0]
        a.out_of_range = b.out_of_range = True
        result = use(battle, synthetic([{"type": "appear"}, {"type": "damage"}]))
        self.assertFalse(a.out_of_range)
        self.assertFalse(result.success)
        self.assertEqual(b.hp, 1000)

    def test_foresight_preserves_upstream_repeated_scheduling(self):
        battle = fixture()
        actor = battle.team1.monsters[0]
        bomb = Technique.create("bomb").model
        actor.moves = [bomb]
        battle.execute_turn(bomb, None)
        self.assertEqual(len(battle.action_queue.pending), 1)
        battle.execute_turn(None, None)
        self.assertEqual(len(battle.action_queue.pending), 1)
        self.assertEqual(battle.action_queue.pending[0][0], 3)

    def test_photogenesis_clock_and_indoor_context(self):
        for hour, indoors, expected in [(12, False, 767), (0, False, 500), (12, True, 500)]:
            with self.subTest(hour=hour, indoors=indoors):
                battle = fixture(hour=hour, indoors=indoors)
                actor = battle.team1.monsters[0]
                actor.hp = 500
                move = synthetic(
                    [{"type": "photogenesis", "parameters": ["6", "12", "18"]}], healing=2
                )
                use(battle, move)
                self.assertEqual(
                    actor.hp, expected
                )  # int((7 + 50*2) * (hunter HP coefficient / 2))

    def test_plague_probability_and_immunity(self):
        battle = fixture()
        target = Host(battle.team2.monsters[0])
        move = synthetic([{"type": "plague", "parameters": ["spyderbite"]}])
        with patch("random.random", return_value=0.9):
            self.assertFalse(use(battle, move).success)
        with patch("random.random", return_value=0.0):
            self.assertTrue(use(battle, move).success)
        self.assertTrue(target.plague.is_infected())
        self.assertFalse(use(battle, move).success)  # already infected

    def test_flinch_confusion_charm_and_wild_branching(self):
        for slug, roll, expected_damage, expected_status in [
            ("flinching", 0.9, 0, StatusCondition.NONE),
            ("flinching", 0.1, 57, StatusCondition.FLINCHING),
            ("charmed", 0.9, 0, StatusCondition.CHARMED),
            ("charmed", 0.1, 57, StatusCondition.CHARMED),
            ("wild", 0.1, 0, StatusCondition.WILD),
            ("wild", 0.9, 57, StatusCondition.WILD),
        ]:
            with self.subTest(status=slug, roll=roll):
                battle = fixture()
                actor, target = battle.team1.monsters[0], battle.team2.monsters[0]
                move = synthetic([{"type": "damage"}])
                move.slug = "ram"  # Charmed resolves target flags by the selected catalogue slug.
                actor.moves = [move]
                battle.apply_condition(actor, slug)
                with patch("random.random", return_value=roll):
                    battle.execute_turn(move, None)
                self.assertEqual(target.hp, 1000 - expected_damage)
                self.assertEqual(actor.status, expected_status)
                self.assertEqual(actor.hp, 875 if slug == "wild" and roll < 0.25 else 1000)
        battle = fixture()
        actor = battle.team1.monsters[0]
        weak, strong = (
            synthetic([{"type": "damage"}], power=1),
            synthetic([{"type": "damage"}], power=2),
        )
        actor.moves = [weak, strong]
        battle.apply_condition(actor, "confused")
        with patch("random.random", return_value=0.0), patch(
            "random.choice", side_effect=lambda choices: choices[-1]
        ):
            battle.execute_turn(weak, None)
        self.assertEqual(battle.team2.monsters[0].hp, 886)

    def test_leech_recovery_and_switch_damage(self):
        battle = fixture()
        a, b = battle.team1.monsters[0], battle.team2.monsters[0]
        a.hp = 500
        battle.apply_condition(b, "lifeleech", a)
        battle.execute_turn(None, None)
        self.assertEqual((a.hp, b.hp), (562, 938))
        battle.apply_condition(a, "recover")
        battle.execute_turn(None, None)
        self.assertEqual(a.hp, 686)  # own recovery and linked leech each add 62
        battle.apply_condition(a, "harpooned")
        battle.execute_turn(1, None)
        self.assertEqual(a.hp, 561)

    def test_stat_move_steps_accumulate_and_cap(self):
        battle = fixture()
        actor = battle.team1.monsters[0]
        move = synthetic([{"type": "statchange", "parameters": ["own_monster"]}])
        move.source_data = {"stat_modifiers": {"speed": {"step": 2}}}
        with patch("random.random", return_value=0):
            for _ in range(5):
                use(battle, move)
        self.assertEqual(actor.get_effective_stat("speed"), 400)
        self.assertEqual(Host(actor).temporary_stat_boosts.get_stage("speed"), 6)

    def test_cooldown_modifier_preserves_upstream_filter_and_limits(self):
        battle = fixture()
        actor = battle.team1.monsters[0]
        damage = Technique.create("ram").model
        meta = Technique.create("skip").model
        actor.moves = [damage, meta]
        damage.cooldown.remaining = meta.cooldown.remaining = 2
        use(
            battle,
            synthetic(
                [
                    {
                        "type": "cooldown_modifier",
                        "parameters": ["own_monster", "0", "sort", "damage"],
                    }
                ]
            ),
        )
        # The pinned implementation updates values NOT matching this filter.
        self.assertEqual((damage.cooldown.remaining, meta.cooldown.remaining), (2, 1))
        from tuxemon_env_engine.engine.upstream.effects.cooldown_modifier import _update_moves

        damage.cooldown.remaining = 0
        _update_moves([Technique(damage)], 5)
        self.assertEqual(damage.cooldown.remaining, 5)
        _update_moves([Technique(damage)], 5)
        self.assertEqual(damage.cooldown.remaining, 5)

    def test_money_scope_forfeit_and_escape_have_observable_results(self):
        battle = fixture()
        actor, target = battle.team1.monsters[0], battle.team2.monsters[0]
        money = synthetic([{"type": "money"}])
        use(battle, money)
        self.assertEqual(battle.team1.money, 57)
        self.assertEqual(target.hp, 1000)
        use(battle, money, hit=1.1)
        self.assertEqual(actor.hp, 943)
        scoped = use(battle, synthetic([{"type": "scope"}]))
        self.assertIn("AR=100", scoped.extras[0])
        self.assertFalse(use(battle, synthetic([{"type": "run"}])).success)
        self.assertFalse(battle.ended)
        battle.session.player.game_variables["method_escape_ai"] = "always"
        self.assertTrue(use(battle, synthetic([{"type": "run"}])).success)
        self.assertTrue(battle.ended)
        battle = fixture()
        use(battle, synthetic([{"type": "forfeit"}]))
        self.assertTrue(battle.team1.is_defeated())
        self.assertFalse(battle.team2.is_defeated())

    def test_upstream_zero_duration_wasting_and_festering_are_not_invented(self):
        for slug in ("wasting", "festering"):
            battle = fixture()
            actor = battle.team1.monsters[0]
            battle.apply_condition(actor, slug)
            battle.execute_turn(None, None)
            self.assertEqual(actor.hp, 1000)

    def test_deepcopy_isolates_status_host_cooldown_and_types(self):
        battle = fixture()
        actor = battle.team1.monsters[0]
        actor.moves = [Technique.create("ram").model]
        battle.apply_condition(actor, "focused")
        copied = deepcopy(battle.team1)
        clone = copied.monsters[0]
        self.assertIs(Host(clone).status.current_status.host.model, clone)
        clone.moves[0].cooldown.remaining = 3
        clone.element = ["fire"]
        Host(clone).status.clear_status(battle.session)
        self.assertEqual(actor.get_effective_stat("dodge"), 150)
        self.assertEqual(actor.moves[0].cooldown.remaining, 0)
        self.assertEqual(actor.element, ["normal"])

    def test_format_rejects_level_or_taste_variation(self):
        battle = fixture()
        battle.team1.monsters[0].level = 49
        with self.assertRaisesRegex(ValueError, "level 50"):
            BattleSimulator(battle.team1, battle.team2)
        battle.team1.monsters[0].level = 50
        battle.team1.monsters[0].taste_warm = "salty"
        with self.assertRaisesRegex(ValueError, "Tastes"):
            BattleSimulator(battle.team1, battle.team2)

    def test_ai_actions_exclude_recharging_moves(self):
        battle = fixture()
        actor = battle.team1.monsters[0]
        actor.moves = [Technique.create("ram").model, Technique.create("earthquake").model]
        actor.moves[1].cooldown.remaining = 2
        actions = BaseAI.get_possible_actions(SimpleNamespaceAI(battle.team1))
        self.assertEqual([action.move.slug for action in actions if action.is_move], ["ram"])


class SimpleNamespaceAI:
    def __init__(self, team):
        self.team = team
