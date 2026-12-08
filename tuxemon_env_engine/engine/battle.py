"""Synchronous 3v3/level-50 host for the official effect and queue code."""

import random
from types import SimpleNamespace

from .adapters import Monster, NPC, Status, Technique
from .context import ACTIVE_SESSION, Variables
from .schema import EffectPhase
from .upstream.action_queue import ActionQueue, EnqueuedAction
from .upstream.combat_rules import CombatRules
from tuxemon_env_engine.models.base_models import Move
from tuxemon_env_engine.models.enums import StatusCondition
from tuxemon_env_engine.strategies.action import Action


class FieldMonsters:
    def __init__(self, battle):
        self.battle = battle
        self.parties = {}

    def get_monsters(self, player):
        return self.parties.get(player, [])

    def get_all_monsters(self):
        return self.parties

    def get_npc_for_monster(self, monster):
        return monster.get_owner()

    def add_monster(self, player, monster):
        self.parties[player] = [monster]
        player.team.active_monster_index = player.team.monsters.index(monster.model)

    def remove_monster(self, monster):
        owner = monster.get_owner()
        self.parties[owner] = [m for m in self.get_monsters(owner) if m != monster]

    def remove_npc(self, player):
        self.parties.pop(player, None)


class Events:
    def __init__(self, battle):
        self.battle = battle

    def publish(self, event, **kwargs):
        battle = self.battle
        battle.events.append(
            {
                "event": event,
                **{
                    key: value.name if isinstance(value, (Monster, NPC)) else value
                    for key, value in kwargs.items()
                },
            }
        )
        if event == "monster_swapped_out":
            monster = kwargs["monster"]
            battle.field_monsters.remove_monster(monster)
            battle.action_queue.remove_monster_actions(monster)
        elif event == "monster_swapped_in":
            battle.add_monster_into_play(
                battle.session, kwargs["player"], kwargs["added"], kwargs["removed"]
            )
            battle.turn_summary.append(
                f"{kwargs['player'].name} switched to {kwargs['added'].name}!"
            )
        elif event == "clean_combat":
            battle.ended = True


class EventActions:
    def __init__(self, battle):
        self.battle = battle

    def execute_action(self, action, arguments, execute):
        if action != "modify_money" or not execute:
            raise ValueError(f"Unexpected headless event action: {action}")
        recipient, amount = arguments
        for player in self.battle.all_players:
            if (recipient == "player" and player.is_player) or player.slug == recipient:
                player.team.money += int(amount)
                return
        raise ValueError(f"Unknown money recipient: {recipient}")


class BattleSimulator(CombatRules):
    """Each execute_turn resolves a pair of choices and prepares the next decision.

    Recharge ticks occur on active monsters before the next choice, matching
    upstream's decision phase. Pending attacks and statuses use its action queue.
    The headless format has no inventory, XP, tastes, or level progression.
    """

    def __init__(self, team1, team2, *, hour=12, indoors=False, allow_escape=False, level=50):
        if type(level) is not int or level not in (50, 100):
            raise ValueError('Battle level must be 50 or 100')
        if not 0 <= hour <= 23:
            raise ValueError("Hour must be in 0..23")
        if any(len(team.monsters) != 3 for team in (team1, team2)):
            raise ValueError("This format requires exactly three monsters per team")
        if any(mon.level != level for team in (team1, team2) for mon in team.monsters):
            raise ValueError(f"This format requires level {level}")
        self.level = level
        if any(
            mon.taste_cold or mon.taste_warm for team in (team1, team2) for mon in team.monsters
        ):
            raise ValueError("Tastes are disabled in this format")
        self.team1, self.team2 = team1, team2
        team1.opponent_team, team2.opponent_team = team2, team1
        self.turn = 1
        self.ended = False
        self.turn_summary, self.battle_history, self.events, self.effect_results = [], [], [], []
        self.last_damage_percent = 0.0
        self.last_effectiveness = 1.0
        self.switched_last_turn = False
        self.all_players = [NPC(team1), NPC(team2)]
        self.players = list(self.all_players)
        self.field_monsters = FieldMonsters(self)
        self.action_queue = ActionQueue()
        self.variables, self.hit_chances = {}, {}
        self.event_bus = Events(self)
        self.damage_log = []
        variables = Variables(
            method_escape="default" if allow_escape else "never",
            method_escape_ai="default" if allow_escape else "never",
        )
        self.session = SimpleNamespace(
            client=SimpleNamespace(
                combat_session=self,
                event_bus=self.event_bus,
                event_engine=EventActions(self),
                map_manager=SimpleNamespace(map_inside=indoors),
            ),
            player=SimpleNamespace(game_variables=variables),
            time=SimpleNamespace(get_time_variables=lambda: SimpleNamespace(hour=hour)),
        )
        token = ACTIVE_SESSION.set(self.session)
        try:
            for player in self.players:
                for monster in player.monsters:
                    # Explicit legacy fixture assignments are converted once.
                    legacy = monster.model.status
                    monster.temporary_stat_boosts
                    if legacy != StatusCondition.NONE and not monster.status.current_status:
                        monster.status.apply_status(
                            self.session, Status.create(legacy.value, monster)
                        )
            self._prepare_decision()
        finally:
            ACTIVE_SESSION.reset(token)

    @property
    def active_monsters(self):
        return [m for player in self.players for m in self.field_monsters.get_monsters(player)]

    @property
    def left_player(self):
        return self.all_players[0]

    @property
    def right_player(self):
        return self.all_players[1]

    @property
    def monsters_in_play_left(self):
        return self.field_monsters.get_monsters(self.left_player)

    @property
    def monsters_in_play_right(self):
        return self.field_monsters.get_monsters(self.right_player)

    @property
    def all_monsters_left(self):
        return self.left_player.party.alive

    @property
    def all_monsters_right(self):
        return self.right_player.party.alive

    @property
    def remaining_players(self):
        return [p for p in self.players if not p.party.is_fainted]

    def get_own_monsters(self, monster):
        return (
            self.monsters_in_play_right
            if monster in self.monsters_in_play_right
            else self.monsters_in_play_left
        )

    def get_party(self, monster):
        return (
            self.all_monsters_right
            if monster in self.monsters_in_play_right
            else self.all_monsters_left
        )

    def get_opponent_monsters(self, monster):
        return (
            self.monsters_in_play_left
            if monster in self.monsters_in_play_right
            else self.monsters_in_play_right
        )

    def get_variable(self, key):
        return self.variables.get(key)

    def set_variable(self, key, value):
        self.variables[key] = value

    def set_tech_hit(self, monster, value=None):
        self.hit_chances[monster] = random.random() if value is None else value

    def get_tech_hit(self, monster):
        return self.hit_chances.get(monster, 0.0)

    def enqueue_action(self, user, technique, target):
        self.action_queue.enqueue(EnqueuedAction(user, technique, target), self.turn)

    def enqueue_damage(self, attacker, defender, damage):
        self.damage_log.append((self.turn, attacker.slug, defender.slug, damage))

    def remove_player(self, player):
        self.players = [p for p in self.players if p != player]

    def reset(self):
        self.action_queue.clear_queue()
        self.action_queue.clear_pending()
        self.ended = True

    def update_tuxepedia(self, player, monster):
        # Collection progress is a presentation/overworld concern.
        return None

    def _sync(self):
        for player in self.all_players:
            for monster in player.monsters:
                monster.sync_status()
                monster.model.update_state()

    def _prepare_decision(self):
        self.action_queue.set_current_turn(self.turn)
        self.action_queue.autoclean_pending()
        self.restore_stranded_monsters()
        if getattr(self, "choose_replacements", False) and self._request_replacements():
            return
        for player in self.players:
            if not self.field_monsters.get_monsters(player) and player.party.alive:
                candidate = player.team.active_monster
                monster = Monster(candidate) if candidate else player.party.alive[0]
                self.add_monster_into_play(self.session, player, monster)
        self._prepare_active_monsters()

    def _prepare_active_monsters(self):
        for monster in self.active_monsters:
            if monster.held_item:
                monster.held_item.use(self.session, monster.get_owner(), monster, held=True)
            status = monster.status.current_status
            if status:
                status.use(self.session, EffectPhase.ON_DECISION)
        for monster in self.active_monsters:
            self.set_tech_hit(monster)
            monster.moves.recharge_moves()
        self._sync()

    def _request_replacements(self):
        vacancies = [
            tuple(i for i, m in enumerate(player.monsters) if not m.is_fainted)
            if not self.field_monsters.get_monsters(player) else ()
            for player in self.all_players
        ]
        self.awaiting_replacement = any(vacancies) and not self.is_battle_over()
        for player, indices in zip(self.all_players, vacancies):
            player.team.replacement_indices = indices if self.awaiting_replacement else None
        return self.awaiting_replacement

    def _replace(self, actions):
        for player, action in zip(self.all_players, actions):
            indices = player.team.replacement_indices
            if (indices and action not in indices) or (not indices and action is not None):
                raise ValueError("Expected a living reserve or a waiting action")
        token = ACTIVE_SESSION.set(self.session)
        try:
            for player, index in zip(self.all_players, actions):
                if index is not None:
                    self.add_monster_into_play(self.session, player, player.monsters[index])
            for monster in list(self.active_monsters):
                if monster.is_fainted:
                    self.field_monsters.remove_monster(monster)
                    self.action_queue.remove_monster_actions(monster)
            self._sync()
            if not self._request_replacements() and not self.is_battle_over():
                self._prepare_active_monsters()
        finally:
            ACTIVE_SESSION.reset(token)

    def _check_party_hp(self):
        for monster in list(self.active_monsters):
            status = monster.status.current_status
            if status:
                status.use(self.session, EffectPhase.CHECK_PARTY_HP)
            if monster.is_fainted:
                self.turn_summary.append(f"{monster.name} fainted!")
                # Official CombatState preserves statuses/boosts on a defeated
                # bench monster. Monster.end_combat applies "faint" at cleanup.
                monster.current_hp = 0
                self.field_monsters.remove_monster(monster)
                self.action_queue.remove_monster_actions(monster)
        self._sync()

    def apply_condition(self, monster, slug, linked=None):
        """Apply an official status through its replacement and lifecycle rules."""
        token = ACTIVE_SESSION.set(self.session)
        try:
            host = Monster(monster)
            status = Status.create(slug, host)
            if linked is not None:
                status.set_linked_monster(Monster(linked))
            result = host.status.apply_status(self.session, status)
            self._sync()
            return result
        finally:
            ACTIVE_SESSION.reset(token)

    def _resolve_queue(self):
        self.action_queue.sort()
        while not self.action_queue.is_empty() and not self.ended:
            action = self.action_queue.pop()
            user, method, target = action.user, action.method, action.target
            from .items import BattleItem
            if isinstance(method, BattleItem):
                result = method.use(self.session, user, target)
                if result.success and target.status.current_status:
                    target.status.current_status.use(self.session, EffectPhase.PERFORM_ITEM)
                self.effect_results.append((self.turn, method.slug, result))
                self.turn_summary.append(f'{user.name} used {method.slug} on {target.name}.')
            if isinstance(method, Status):
                if target.status.has_status(method.slug):
                    result = method.use(self.session, EffectPhase.PERFORM_STATUS)
                    self.effect_results.append((self.turn, method.slug, result))
            elif isinstance(method, Technique) and user is not None:
                if user.is_fainted or target.is_fainted:
                    continue
                before = target.current_hp
                self.set_variable("action_tech", method.slug)
                result, status_result = self.apply_technique(self.session, method, user, target)
                # CombatState also consumes the returned status list after
                # CombatSession applied it; keep the same stacking behavior.
                if status_result and status_result.statuses:
                    user.status.apply_status(self.session, random.choice(status_result.statuses))
                self.effect_results.append((self.turn, method.slug, result))
                damage = max(0, before - target.current_hp)
                self.turn_summary.append(
                    f"{user.name} used {method.name}: {'success' if result.success else 'no effect'}; {damage} damage to {target.name}."
                )
                self.turn_summary.extend(result.extras)
                if result.should_tackle:
                    self.enqueue_damage(user, target, result.damage)
                if user.model.owner is self.team1:
                    self.last_damage_percent = damage / target.hp * 100
                    self.last_effectiveness = result.element_multiplier or 1.0
                if method.slug == "swap" and user.model.owner is self.team1:
                    self.switched_last_turn = True
            self._check_party_hp()
            self.action_queue.sort()

    def execute_turn(self, team1_action, team2_action):
        from .items import ItemChoice, item_actions
        if self.is_battle_over():
            return "Battle is already over."
        teams = (self.team1, self.team2)
        actions = [a.value if isinstance(a, Action) else a for a in (team1_action, team2_action)]
        if getattr(self, "awaiting_replacement", False):
            return self._replace(actions)
        actors = [Monster(team.active_monster) if team.active_monster else None for team in teams]
        # Reject invalid move choices before mutating either side.
        for index, (actor, action) in enumerate(zip(actors, actions)):
            if isinstance(action, ItemChoice) and action not in item_actions(teams[index]):
                raise ValueError('Item action unavailable or items disabled')
            if actor and self.skips_decision(actor):
                continue
            if isinstance(action, Move):
                available = actor.model.available_moves if actor else []
                selected = next((m for m in available if m.instance_id == action.instance_id), None)
                if selected is None:
                    raise ValueError(
                        f"Technique unavailable (unknown, recharging or condition failed): {action.name}"
                    )
                # Search policies may return a copied action. Execute its live
                # technique so cooldown and mutable type/power state stay owned.
                actions[index] = selected
            if action is not None and not isinstance(action, (Move, int, ItemChoice)):
                raise ValueError("Expected a move, switch index or None")
        self.turn_summary = [f"=== Turn {self.turn} ==="]
        self.last_damage_percent, self.last_effectiveness, self.switched_last_turn = 0.0, 1.0, False
        token = ACTIVE_SESSION.set(self.session)
        try:
            for team, actor, action, opponent in zip(teams, actors, actions, reversed(teams)):
                if actor is None or self.skips_decision(actor):
                    continue
                if isinstance(action, ItemChoice):
                    self.enqueue_action(actor.get_owner(), team.inventory[action.slug],
                                        Monster(team.monsters[action.target]))
                    continue
                if isinstance(action, int):
                    if (
                        not team.can_switch
                        or not 0 <= action < len(team.monsters)
                        or team.monsters[action].hp <= 0
                        or action == team.active_monster_index
                    ):
                        self.turn_summary.append(f"Switch failed for {team.name}.")
                        continue
                    technique, target = Technique.create("swap"), Monster(team.monsters[action])
                elif isinstance(action, Move):
                    technique = Technique(action)
                    # Self-only techniques must still work while the enemy is airborne.
                    enemy_target = any(
                        technique.target.get(k, False)
                        for k in ("enemy_monster", "enemy_team", "enemy_trainer")
                    )
                    # An entry-hazard KO can leave a fainted monster on the
                    # official field until the next action/HP check. Preserve
                    # that target so resolution skips the attack as upstream
                    # does, rather than wrapping Team.active_monster == None.
                    if enemy_target or not technique.target:
                        target = next(
                            (m for m in self.active_monsters if m.model.owner is opponent), None
                        )
                        if target is None:
                            continue
                    else:
                        target = actor
                else:
                    continue
                # The official switch menu enqueues Swap directly. Sleep,
                # confusion and other technique overrides do not replace it.
                if not isinstance(action, int):
                    self.set_variable("action_tech", technique.slug)
                    technique = self.pre_checking(self.session, actor, technique, target)
                self.enqueue_action(actor, technique, target)
            self.action_queue.autoclean_pending()
            self.action_queue.from_pending_to_action(self.turn)
            self._resolve_queue()
            if not self.ended:
                self.action_queue.autoclean_pending()
                self.action_queue.from_pending_to_action(self.turn)
                self.apply_statuses(self.session)
                self._resolve_queue()
            self._check_party_hp()
            if self.team1.is_defeated() and self.team2.is_defeated():
                self.turn_summary.append("Both teams are defeated. Draw!")
            elif self.team1.is_defeated() or self.team2.is_defeated():
                winner = self.team2 if self.team1.is_defeated() else self.team1
                self.turn_summary.append(f"{winner.name} wins the battle!")
            summary = "\n".join(self.turn_summary)
            self.battle_history.append(summary)
            self.turn += 1
            if not self.is_battle_over():
                self._prepare_decision()
            return summary
        finally:
            ACTIVE_SESSION.reset(token)

    def calculate_damage(self, attacker, defender, move, return_effectiveness=False):
        from tuxemon_env_engine.core.damage_calculator import DamageCalculator

        result = DamageCalculator.calculate(attacker, defender, move)
        return result if return_effectiveness else result[0]

    def is_battle_over(self):
        return self.ended or self.team1.is_defeated() or self.team2.is_defeated()

    def get_status(self):
        return f"Turn {self.turn}\n\n{self.team1.name}'s Team:\n{self.team1.get_team_status()}\n\n{self.team2.name}'s Team:\n{self.team2.get_team_status()}"

    def get_final_summary(self):
        if self.team1.is_defeated() and self.team2.is_defeated():
            result = "Draw!"
        elif self.team1.is_defeated() or self.team2.is_defeated():
            result = f"{self.team2.name if self.team1.is_defeated() else self.team1.name} wins!"
        elif self.ended:
            result = "Battle ended by a system action."
        else:
            result = "Battle is still ongoing"
        return f"=== Final Battle Summary ===\n{self.get_status()}\nBattle Result: {result}"
