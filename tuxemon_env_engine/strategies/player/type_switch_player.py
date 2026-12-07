# strategies/player/type_switch_player.py
from typing import Optional
from tuxemon_env_engine.strategies.action import Action
from .type_effective_player import TypeEffectivenessPlayerStrategy
from tuxemon_env_engine.core.type_chart import TypeChart


class TypeAdvantageSwitcherStrategy(TypeEffectivenessPlayerStrategy):
    """Switches to monsters with type advantage"""

    def __init__(self, team, opponent_team):
        super().__init__(team, opponent_team)
        self.type_chart = TypeChart()

    def _find_best_switch(self) -> Optional[int]:
        """Find best monster to switch to based on type advantage"""
        if not self.team.can_switch:
            return None
        if not self.opponent_team.active_monster:
            return None

        best_idx = None
        best_score = -float('inf')

        for i, monster in enumerate(self.team.monsters):
            if (monster and monster.hp > 0 and
                    monster != self.team.active_monster):

                # Calculate how well this monster matches up
                score = self.type_chart.get_matchup_score(
                    monster, self.opponent_team.active_monster
                )

                # Consider defensive matchup too
                def_score = self.type_chart.get_matchup_score(
                    self.opponent_team.active_monster, monster
                )

                total_score = score * 2 - def_score

                if total_score > best_score:
                    best_score = total_score
                    best_idx = i

        return best_idx

    def select_action(self) -> Optional[Action]:
        if not self.team.active_monster or self.team.active_monster.hp <= 0:
            actions = self.get_possible_actions()
            switches = [a for a in actions if a.is_switch]
            return switches[0] if switches else None

        # Check if switching is beneficial
        best_switch_idx = self._find_best_switch()

        if best_switch_idx is not None:
            # Evaluate current matchup
            current_score = self.type_chart.get_matchup_score(
                self.team.active_monster, self.opponent_team.active_monster
            )

            switch_monster = self.team.monsters[best_switch_idx]
            switch_score = self.type_chart.get_matchup_score(
                switch_monster, self.opponent_team.active_monster
            )

            # Switch if significantly better
            if switch_score > current_score * 1.3:
                return Action(is_switch=True, value=best_switch_idx)

        # Otherwise use best move
        return super().select_action()
