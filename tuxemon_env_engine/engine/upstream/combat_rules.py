# SPDX-License-Identifier: GPL-3.0
# Copyright (c) 2014-2026 William Edwards <shadowapex@gmail.com>, Benjamin Bean <superman2k5@gmail.com>
# Adapted for headless battles; see manifest.json and README.md.
from __future__ import annotations
import logging, random
from typing import TYPE_CHECKING
from tuxemon_env_engine.engine.schema import EffectPhase, TargetType
from tuxemon_env_engine.engine.adapters import Technique
from tuxemon_env_engine.engine.context import get_event_bus
if TYPE_CHECKING:
    from tuxemon_env_engine.engine.adapters import Monster, NPC
    from tuxemon_env_engine.engine.context import Session
    from .core_effect import TechEffectResult, StatusEffectResult
logger = logging.getLogger(__name__)

class CombatRules:
    def get_targets_from_map(
        self, target_type: str, user: Monster, target: Monster
    ) -> list[Monster]:
        """
        Get the targets from the target map.

        Parameters:
            target_type: The type of target (e.g. "own_monster", etc.)
            user: The Monster object that used the technique.
            target: The Monster object being targeted by the technique.
        Returns:
            A list of Monster objects.
        """
        target_map = {
            "enemy_monster": [target],
            "enemy_team": self.get_own_monsters(target),
            "enemy_trainer": self.get_party(target),
            "own_monster": [user],
            "own_team": self.get_own_monsters(user),
            "own_trainer": self.get_party(user),
        }

        return list(target_map.get(target_type, []))

    def get_targets(
        self, tech: Technique, user: Monster, target: Monster
    ) -> list[Monster]:
        """
        Get the targets.

        Parameters:
            tech: The Technique object that is being applied.
            user: The Monster object that used the technique.
            target: The Monster object being targeted by the technique.

        Returns:
            A list of Monster objects.
        """
        targets: set[Monster] = set()
        for target_type in list(TargetType):
            if tech.target[target_type]:
                targets.update(
                    self.get_targets_from_map(target_type, user, target)
                )

        if not targets:
            logger.error(f"{tech.name} has all its targets set to False")

        return list(targets)

    def get_target_monsters(
        self, targets: list[str], user: Monster, target: Monster
    ) -> list[Monster]:
        """
        Retrieves a list of monsters based on the provided targets and combat state.

        Parameters:
            targets: A list of targets to retrieve monsters for (own_monster, etc.).
            user: The monster initiating the combat.
            target: The target monster in the combat.

        Returns:
            A list of monsters matching the provided targets.

        Raises:
            ValueError: If an objective is not a valid TargetType.
        """
        monsters = []
        for objective in targets:
            if objective not in list(TargetType):
                raise ValueError(f"{objective} isn't among {list(TargetType)}")
            monsters.extend(self.get_targets_from_map(objective, user, target))
        return monsters

    def skips_decision(self, monster: Monster) -> bool:
        """
        Whether the monster sits out the decision phase this round.

        Charging, locked and disappeared monsters don't choose an action: the
        effect that put them in that state already scheduled one on the
        pending queue. A monster that used foresight is deliberately not
        included, because it picks a new action even though it has another
        one coming.
        """
        return (
            monster.is_charging
            or monster.locked_turns_left > 0
            or monster.out_of_range
        )

    def restore_stranded_monsters(self) -> None:
        """
        Charging, locked and disappeared monsters skip the decision phase
        because the effect that put them in that state scheduled their action
        on the pending queue. If that action is dropped (its target fainted,
        or the turn it was due for has passed), the monster would neither act
        nor ever be asked to choose, so its state is cleared and it takes part
        in the next decision phase.
        """
        for monster in self.active_monsters:
            if self.action_queue.has_pending_for(monster):
                continue
            if monster.out_of_range:
                logger.debug(f"{monster.name} has no way back, restoring it")
                monster.out_of_range = False
                self.event_bus.publish("monster_appeared", user=monster)
            if monster.is_charging:
                logger.debug(f"{monster.name} lost its charged move")
                monster.is_charging = False
                monster.charged_technique = None
            if monster.locked_turns_left > 0:
                logger.debug(f"{monster.name} lost its locked move")
                monster.locked_turns_left = 0
                monster.locked_move = None

    def apply_statuses(self, session: Session) -> None:
        """
        Applies and updates status effects for all active monsters.
        """
        for monster in self.active_monsters:
            for status in monster.status.get_statuses():
                if len(self.remaining_players) > 1:
                    if status.validate_monster(session, monster):
                        status.tick_turn()
                        self.enqueue_action(None, status, monster)

    def add_monster_into_play(
        self,
        session: Session,
        player: NPC,
        monster: Monster,
        removed: Monster | None = None,
    ) -> None:
        self.field_monsters.add_monster(player, monster)

        for mon in self.active_monsters:
            mon.status.remove_bonded_statuses(session)

        phase = EffectPhase.SWAP_MONSTER

        entry_status = monster.status.current_status
        if entry_status:
            entry_status.use(session, phase)

        if removed:
            exit_status = removed.status.current_status
            if exit_status:
                exit_status.use(session, phase)

        self.event_bus.publish(
            "monster_added", player=player, monster=monster, removed=removed
        )

    def pre_checking(
        self,
        session: Session,
        monster: Monster,
        technique: Technique,
        target: Monster,
    ) -> Technique:
        """
        Pre checking allows to check if there are statuses
        or other conditions that change the chosen technique.
        """
        logger.debug(f"[PreCheck Start] {monster.name} using {technique.slug}")
        status = monster.status.current_status
        if status:
            result_status = status.use(session, EffectPhase.PRE_CHECKING)
            if result_status.techniques:
                technique = random.choice(result_status.techniques)

        if monster.plague.is_infected() and any(
            technique.target.get(target_type, False)
            for target_type in ["enemy_monster", "enemy_team", "enemy_trainer"]
        ):
            slug = monster.plague.get_most_severe_plague_slug()
            if slug:
                alt_technique = Technique.create(slug)
                result = alt_technique.use(session, monster, target)
                if result.success:
                    logger.debug(
                        f"[Plague Override] {monster.name} switches to {alt_technique.slug}"
                    )
                    technique = alt_technique
        logger.debug(f"[PreCheck End] {monster.name} using {technique.slug}")
        return technique

    def apply_technique(
        self, session: Session, tech: Technique, user: Monster, target: Monster
    ) -> tuple[TechEffectResult, StatusEffectResult | None]:
        pre_status = user.status.current_status
        result = tech.use(session, user, target)
        logger.debug(
            f"{user.name} used {tech.slug} on {target.name} > success={result.success}"
        )

        status_result = None
        status = user.status.current_status
        # Only run the PERFORM_TECH phase on a status the user already had
        # before this technique executed. Otherwise a technique that grants a
        # status to its own user (e.g. Life Surge granting "chargedup") would
        # have that status consumed by this same action's PERFORM_TECH hook.
        if status and status is pre_status:
            status_result = status.use(session, EffectPhase.PERFORM_TECH)
            if status_result.statuses:
                chosen = random.choice(status_result.statuses)
                user.status.apply_status(session, chosen)
                get_event_bus().publish("status_applied")

        return result, status_result
