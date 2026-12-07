# strategies/action.py
from typing import Union, Optional
from tuxemon_env_engine.models.base_models import Move


class Action:
    """
    Unified Action class for all AI strategies.
    Represents a move, switch, or trainer-item choice.
    """

    def __init__(self, is_switch: bool, value: Union[Move, int]):
        self.is_switch = is_switch
        self.value = value

        from tuxemon_env_engine.engine.items import ItemChoice

        # Validate
        if is_switch and not isinstance(value, int):
            raise ValueError(f"Switch action requires int index, got {type(value)}")
        if not is_switch and not isinstance(value, (Move, ItemChoice)):
            raise ValueError(f"Move action requires Move object, got {type(value)}")

    @property
    def is_move(self) -> bool:
        return not self.is_switch and isinstance(self.value, Move)

    @property
    def move(self) -> Optional[Move]:
        return self.value if self.is_move else None

    @property
    def switch_index(self) -> Optional[int]:
        return self.value if self.is_switch else None

    def __repr__(self) -> str:
        if self.is_switch:
            return f"Switch({self.value})"
        return f"Action({self.value!r})"

    def __eq__(self, other):
        if not isinstance(other, Action):
            return False
        if self.is_switch != other.is_switch:
            return False
        if self.is_switch:
            return self.value == other.value
        return (
            self.value == other.value
            if not self.is_move or not other.is_move
            else self.value.instance_id == other.value.instance_id
        )

    def __hash__(self):
        if self.is_switch:
            return hash(("switch", self.value))
        return hash(("move", self.value.instance_id if self.is_move else self.value))
