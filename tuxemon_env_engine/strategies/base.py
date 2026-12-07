# strategies/base.py
from abc import ABC, abstractmethod
from typing import Optional, List
from tuxemon_env_engine.models.team import Team
from tuxemon_env_engine.strategies.action import Action


class BaseAI(ABC):
    """Base class for all AI strategies"""

    def __init__(self, team: Team, opponent_team: Team):
        self.team = team
        self.opponent_team = opponent_team

    @abstractmethod
    def select_action(self) -> Optional[Action]:
        """Select best action"""
        pass

    def get_possible_actions(self, team: Optional[Team] = None) -> List[Action]:
        """Get all legal actions"""
        if team is None:
            team = self.team

        if team.active_monster is None:
            # Replacement-on-entry KO: no living actor can issue a command.
            return []

        actions = []

        # Add moves from active monster
        if team.active_monster:
            for move in team.active_monster.available_moves:
                actions.append(Action(is_switch=False, value=move))

        # Add switches to healthy monsters
        for i, monster in enumerate(team.monsters):
            if (team.can_switch and monster and monster.hp > 0 and
                    monster is not team.active_monster):
                actions.append(Action(is_switch=True, value=i))

        from tuxemon_env_engine.engine.items import item_actions
        actions.extend(Action(False, item) for item in item_actions(team))
        return actions

    def is_valid_action(self, action: Action, team: Optional[Team] = None) -> bool:
        """Check if action is valid"""
        if team is None:
            team = self.team

        from tuxemon_env_engine.engine.items import ItemChoice, item_actions
        if isinstance(action.value, ItemChoice):
            return action.value in item_actions(team)
        if action.is_switch:
            if not team.can_switch:
                return False
            idx = action.switch_index
            if idx is None:
                return False
            if idx < 0 or idx >= len(team.monsters):
                return False
            target = team.monsters[idx]
            if not target or target.hp <= 0:
                return False
            if target == team.active_monster:
                return False
            return True
        else:
            if not team.active_monster:
                return False
            move = action.move
            if not move:
                return False
            return move in team.active_monster.available_moves

    def reset(self):
        """Reset AI state for new battle"""
        pass
