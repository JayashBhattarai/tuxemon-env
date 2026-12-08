"""Player-facing copy of a position under independently sampled hidden chance."""
from copy import deepcopy
import random

from tuxemon_env_engine.strategies.search import action_key, transition
from .session import chance, joint_commands, legal_slots, observe, outcome


class StateSnapshot:
    def __init__(self, battle, turn_cap):
        self._battle = battle
        self.turn_cap = turn_cap

    @property
    def level(self):
        return self._battle.level

    @property
    def done(self):
        return self._battle.is_battle_over() or self._battle.turn > self.turn_cap

    @property
    def score(self):
        return outcome(self._battle)

    @property
    def phase(self):
        if self.done:
            return "finished"
        return "replacement" if getattr(self._battle, "awaiting_replacement", False) else "turn"

    def legal_actions(self, side):
        return tuple(legal_slots(self._battle, side)) if not self.done else ()

    def observation(self, side):
        return observe(self._battle, side, self.done)


def sample_consistent_state(session, agent_id, rng):
    from .session import PLAYERS
    if agent_id not in PLAYERS:
        raise ValueError("Unknown player")
    battle = deepcopy(session.battle)
    with chance(rng):
        for monster in battle.active_monsters:
            battle.set_tech_hit(monster)
        for _, action in battle.action_queue.pending:
            action.sub_priority = random.random()
    return StateSnapshot(battle, session.turn_cap)


def step_sim(state, actions, seed):
    if state.done:
        raise RuntimeError("Cannot advance a terminal position")
    first, second = joint_commands(state._battle, actions)
    with chance(random.Random(seed)):
        child = transition(state._battle, 0, action_key(first), action_key(second),
                           seed, sample_hidden=True)
    return StateSnapshot(child, state.turn_cap)

