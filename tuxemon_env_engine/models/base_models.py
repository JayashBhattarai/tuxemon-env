from dataclasses import dataclass, field
from typing import List, Union, Dict
from .enums import MonsterState, StatusCondition
from uuid import uuid4
from tuxemon_env_engine.engine.upstream.cooldown import Cooldown


@dataclass
class Move:
    """Represents an attack move that a monster can use"""

    name: str
    power: float
    element: str
    accuracy: float
    move_type: str
    stat_changes: Dict[str, int] = field(default_factory=dict)  # {stat_name: change_amount}
    affects_user: bool = False  # Whether the stat change affects user (False = affects target)
    status_effect: StatusCondition = StatusCondition.NONE
    status_chance: int = 0
    elements: List[str] = field(default_factory=list)
    user_status_changes: List[str] = field(default_factory=list)
    target_status_changes: List[str] = field(default_factory=list)
    slug: str = ""
    effects: List[Dict] = field(default_factory=list)
    speed: str = "normal"
    recharge: int = 0
    potency: float = 0.0
    target: Dict[str, bool] = field(default_factory=dict)
    runtime_supported: bool = True
    runtime_issues: List[str] = field(default_factory=list)
    source_data: Dict = field(default_factory=dict)
    healing_power: float = 0.0
    sort: str = "damage"
    cooldown: Cooldown = field(default_factory=Cooldown, repr=False, compare=False)
    default_stats: Dict = field(default_factory=dict, repr=False, compare=False)
    instance_id: object = field(default_factory=uuid4, compare=False)
    hit: bool = field(default=False, compare=False)
    attempts: int = field(default=0, compare=False)
    successes: int = field(default=0, compare=False)
    failures: int = field(default=0, compare=False)

    def __post_init__(self):
        self.elements = [
            value.strip().lower()
            for value in (self.elements or ([self.element] if self.element else []))
        ]
        self.element = self.elements[0] if self.elements else ""
        if not 0 <= self.accuracy <= 100:
            raise ValueError("Move accuracy must be a percentage between 0 and 100")
        if self.power < 0:
            raise ValueError("Move power cannot be negative")
        if self.move_type not in {"melee", "ranged", "touch", "reach", "reliable", "special"}:
            raise ValueError(f"Unknown technique range: {self.move_type}")
        self.cooldown.duration = self.recharge
        self.cooldown.min_remaining = self.source_data.get("min_recharge", 0)
        self.cooldown.delay_turns = self.source_data.get("initial_delay", 0)
        self.cooldown.charge = self.source_data.get("starting_charge", 0)
        self.cooldown.multiplier = self.source_data.get("cooldown_multiplier", 1.0)
        self.default_stats = dict(
            power=self.power,
            accuracy=self.accuracy / 100,
            potency=self.potency,
            healing_power=self.healing_power,
        )

    @property
    def is_recharging(self):
        return self.cooldown.is_recharging

    @property
    def range(self):
        return self.move_type

    @property
    def is_special(self):
        return self.move_type == "special"


@dataclass(eq=False)
class Monster:
    """Represents a battle monster with stats and moves"""

    name: str
    hp: int
    max_hp: int
    melee: int
    ranged: int
    armour: int
    dodge: int
    speed: int
    element: Union[str, List[str]]
    moves: List[Move]
    state: MonsterState = field(default=MonsterState.ACTIVE)
    status: StatusCondition = field(default=StatusCondition.NONE)
    stat_stages: Dict[str, int] = field(
        default_factory=lambda: {
            "melee": 0,
            "ranged": 0,
            "armour": 0,
            "dodge": 0,
            "speed": 0,
            "accuracy": 0,
            "evasion": 0,
        }
    )

    level: int = 50
    slug: str = ""
    source_data: Dict = field(default_factory=dict, repr=False)
    instance_id: object = field(default_factory=uuid4, repr=False)
    status_handler: object = field(default=None, repr=False)
    plague_handler: object = field(default=None, repr=False)
    temporary_stat_boosts: object = field(default=None, repr=False)
    owner: object = field(default=None, repr=False)
    engine_adapter: object = field(default=None, repr=False)
    fallback_moves: List[Move] = field(default_factory=list, repr=False)
    out_of_range: bool = False
    is_charging: bool = False
    locked_turns_left: int = 0
    is_confused: bool = False
    steps: float = 0.0
    taste_cold: str = None
    taste_warm: str = None
    held_item: object = field(default=None, repr=False)

    def update_state(self):
        """Update monster's state based on current HP"""
        self.state = MonsterState.FAINTED if self.hp <= 0 else MonsterState.ACTIVE

    def __post_init__(self):
        """Initialize monster state after creation"""
        self.update_state()
        if isinstance(self.element, str):
            self.element = [self.element]
        self.element = [element.strip().lower() for element in self.element]

    def get_effective_stat(self, stat_name: str) -> int:
        """Read the official cumulative-stage and source-owned flat contributions."""
        from tuxemon_env_engine.engine.adapters import Monster as OfficialMonster

        return getattr(OfficialMonster(self).get_combat_stats(), stat_name, 1)

    def apply_stat_change(self, stat_name: str, change: int) -> str:
        """Apply a stat stage change and return a message"""
        if stat_name not in self.stat_stages:
            return f"{stat_name} is not a valid stat"

        old_stage = self.stat_stages[stat_name]
        new_stage = max(-6, min(6, old_stage + change))
        self.stat_stages[stat_name] = new_stage
        if stat_name in ("hp", "melee", "ranged", "armour", "dodge", "speed"):
            from tuxemon_env_engine.engine.adapters import Monster as OfficialMonster

            OfficialMonster(self).temporary_stat_boosts.add_stage("local", stat_name, change)

        if new_stage > old_stage:
            direction = "rose"
        elif new_stage < old_stage:
            direction = "fell"
        else:
            return f"{self.name}'s {stat_name} won't go any {'higher' if change > 0 else 'lower'}!"

        stages_changed = abs(new_stage - old_stage)
        stage_word = "sharply" if stages_changed >= 2 else ""

        return f"{self.name}'s {stat_name} {direction} {stage_word}!"

    @property
    def available_moves(self):
        """Moves selectable at the current decision boundary; bench cooldowns pause."""
        if self.hp <= 0 or self.out_of_range or self.is_charging or self.locked_turns_left:
            return []
        from tuxemon_env_engine.engine.adapters import Monster as OfficialMonster, Technique

        actor = OfficialMonster(self)
        opponent_team = self.owner.opponent_team if self.owner else None
        opponent = opponent_team.active_monster if opponent_team else None

        def usable(move):
            # Official normal move menus test conditions against the target;
            # system Run/Swap instead validate the acting monster.
            target = (
                actor
                if move.slug in ("menu_run", "swap") or opponent is None
                else OfficialMonster(opponent)
            )
            return Technique(move).can_use(None, target)

        moves = [move for move in self.moves if usable(move)]
        if moves:
            return moves
        return [move for move in self.fallback_moves if usable(move)]
