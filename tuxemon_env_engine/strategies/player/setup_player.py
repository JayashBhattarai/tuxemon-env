# strategies/player/setup_player.py
from typing import Optional, List
from tuxemon_env_engine.strategies.action import Action
from .base_player import BasePlayerStrategy
from tuxemon_env_engine.models.enums import StatusCondition


class SetupMovePlayerStrategy(BasePlayerStrategy):
    """Prioritizes setup moves (status, buffs) before attacking"""

    def __init__(self, team, opponent_team, setup_turns: int = 3):
        super().__init__(team, opponent_team)
        self.setup_turns_remaining = setup_turns
        self.total_setup_turns = setup_turns
        self.just_switched = False

    def _is_setup_move(self, move) -> bool:
        """Check if move is a setup move"""
        if any(effect["type"] in ("give", "statchange") for effect in move.effects):
            return True
        if move.user_status_changes or move.target_status_changes:
            return True
        # Check for status effects that affect user
        if hasattr(move, 'affects_user') and move.affects_user:
            return True

        # Check for status effects on opponent
        if hasattr(move, 'status_effect') and move.status_effect != StatusCondition.NONE:
            return True

        # Check for stat changes
        if hasattr(move, 'stat_changes') and move.stat_changes:
            return True

        return False

    def _get_setup_moves(self) -> List[Action]:
        """Get all setup moves available"""
        actions = self.get_possible_actions()
        return [a for a in actions if a.is_move and self._is_setup_move(a.move)]

    def select_action(self) -> Optional[Action]:
        # Handle fainted monster
        if not self.team.active_monster or self.team.active_monster.hp <= 0:
            actions = self.get_possible_actions()
            switches = [a for a in actions if a.is_switch]
            if switches:
                self.setup_turns_remaining = self.total_setup_turns
                self.just_switched = True
                return switches[0]
            return None

        # Check if we should use setup moves
        setup_moves = self._get_setup_moves()

        should_setup = (self.setup_turns_remaining > 0 or
                        self.just_switched or
                        (self.opponent_team.active_monster and
                         self.opponent_team.active_monster.status == StatusCondition.NONE))

        if should_setup and setup_moves:
            self.setup_turns_remaining -= 1
            self.just_switched = False
            return setup_moves[0]  # Use first setup move

        # Otherwise use highest damage move
        actions = self.get_possible_actions()
        moves = [a for a in actions if a.is_move]

        if moves:
            best_move = max(moves, key=lambda a: self._calculate_raw_damage(
                a.move, self.team.active_monster, self.opponent_team.active_monster
            ))
            return best_move

        return None
