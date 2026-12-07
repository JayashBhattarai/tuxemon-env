from typing import List, Optional
from uuid import uuid4
from .base_models import Monster
from .enums import MonsterState
from .enums import StatusCondition
from tuxemon_env_engine.config import Config
from tuxemon_env_engine.engine.context import Variables


class Team:
    """Represents a team of 3 monsters"""

    def __init__(self, monsters: List[Monster], name: str):
        if len(monsters) != Config.TEAM_SIZE:
            raise ValueError("Each team must have exactly 3 monsters")
        self.monsters: List[Monster] = monsters
        self.active_monster_index: int = 0  # Index of currently active monster
        self.name: str = name
        self.slug = f"team_{uuid4().hex}"
        self.opponent_team = None
        self.is_player = False
        self.money = 0
        self.game_variables = Variables()
        for monster in self.monsters:
            monster.owner = self
            monster.update_state()

    @property
    def active_monster(self) -> Optional[Monster]:
        """Returns the currently active monster, or None if team is defeated"""
        if self.is_defeated():
            return None
        monster = self.monsters[self.active_monster_index]
        return monster if monster.state == MonsterState.ACTIVE else None

    def switch_monster(self, index: int) -> str:
        """Switch active monster to another monster in the team"""
        if not self.can_switch:
            raise ValueError("Active monster is trapped")
        if index < 0 or index >= len(self.monsters):
            raise ValueError("Invalid monster index")
        if self.monsters[index].state == MonsterState.FAINTED:
            raise ValueError("Cannot switch to fainted monster")
        if index == self.active_monster_index:
            raise ValueError("Monster is already active")

        self.active_monster_index = index
        switched_monster = self.active_monster
        if not switched_monster:
            raise ValueError("Error switching to monster")
        return f"{self.name} switched to {switched_monster.name}!"

    @property
    def can_switch(self) -> bool:
        active = self.active_monster
        return active is None or (
            not active.out_of_range
            and not active.is_charging
            and not active.locked_turns_left
            and active.status not in (StatusCondition.GRABBED, StatusCondition.STUCK)
        )

    def get_next_available_monster(self) -> Optional[int]:
        """Find the next non-fainted monster in the team"""
        for i, monster in enumerate(self.monsters):
            if i != self.active_monster_index and monster.state == MonsterState.ACTIVE:
                return i
        return None

    def is_defeated(self) -> bool:
        """Check if all monsters in the team are fainted"""
        return all(monster.state == MonsterState.FAINTED for monster in self.monsters)

    def get_team_status(self) -> str:
        """Generate a status report for all monsters in the team"""
        status = []
        for i, monster in enumerate(self.monsters):
            active_status = (
                " (Active)"
                if i == self.active_monster_index and monster.state == MonsterState.ACTIVE
                else f" ({monster.state.value})"
            )
            status.append(f"{monster.name}: {monster.hp}/{monster.max_hp} HP{active_status}")
        return "\n".join(status)
