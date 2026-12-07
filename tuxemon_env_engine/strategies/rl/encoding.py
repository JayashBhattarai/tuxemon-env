"""Frozen level-50 RL observation and shared command-slot mapping."""
import numpy as np
from tuxemon_env_engine.config import Config
from tuxemon_env_engine.core.type_chart import TypeChart
from tuxemon_env_engine.core.damage_calculator import DamageCalculator
from tuxemon_env_engine.strategies.search import legal_actions

# Four learned slots, two fallback slots, three roster switch slots, then wait.
MOVE_SLOTS = 6
ACTION_DIM = 10
STATE_DIM = 25 + MOVE_SLOTS * 4 + 3


def move_slots(actor):
    moves = [None] * MOVE_SLOTS
    if actor is not None:
        if len(actor.moves) > 4 or len(actor.fallback_moves) > 2:
            raise ValueError("Moveset exceeds the pinned RL action layout")
        moves[: len(actor.moves)] = actor.moves
        moves[4 : 4 + len(actor.fallback_moves)] = actor.fallback_moves
    return moves


def command_slots(team):
    positions = {id(move): i for i, move in enumerate(move_slots(team.active_monster)) if move}
    slots = {}
    for action in legal_actions(team):
        if action is None:
            index = ACTION_DIM - 1
        elif action.is_switch:
            index = MOVE_SLOTS + action.switch_index
        elif action.is_move:
            index = positions[id(action.move)]
        else:
            raise ValueError("RL battle format requires items off")
        slots[index] = action
    return slots, [i in slots for i in range(ACTION_DIM)]


def _monster_stats(m, denom: float = 300.0) -> list:
    """hp_ratio + 5 normalised stats for a monster."""
    hp_ratio = m.hp / m.max_hp if m.max_hp > 0 else 0.0
    return [
        hp_ratio,
        m.melee / denom,
        m.ranged / denom,
        m.armour / denom,
        m.dodge / denom,
        m.speed / denom,
    ]


def _best_type_mult(attacker_elems, defender_elems) -> float:
    """Max type-effectiveness multiplier between two element lists."""
    return max(
        (Config.TYPE_EFFECTIVENESS[a][d] for a in attacker_elems for d in defender_elems),
        default=1.0,
    )


def encode_state(battle, my_team, opp_team, *, normalize_level_stats=False) -> np.ndarray:
    """Encode visible team state, move values, recharge and potential switch matchups."""
    my_active = my_team.active_monster
    opp_active = opp_team.active_monster

    same_monster = my_active is opp_active

    my_hp_ratios = [m.hp / m.max_hp if m.max_hp > 0 else 0.0 for m in my_team.monsters]
    opp_hp_ratios = [m.hp / m.max_hp if m.max_hp > 0 else 0.0 for m in opp_team.monsters]

    my_alive = sum(1 for r in my_hp_ratios if r > 0)
    opp_alive = sum(1 for r in opp_hp_ratios if r > 0)
    alive_norm = len(my_team.monsters) or 1

    my_adv = _best_type_mult(
        my_active.element if my_active else [], opp_active.element if opp_active else []
    )
    opp_adv = _best_type_mult(
        opp_active.element if opp_active else [], my_active.element if my_active else []
    )

    turn_ratio = (battle.turn - 1) / Config.MAX_TURNS
    denom = 300.0
    if normalize_level_stats:
        from tuxemon_env_engine.models.stat_calculator import LEVEL_COEFFICIENT

        denom *= (battle.level + LEVEL_COEFFICIENT) / (50 + LEVEL_COEFFICIENT)

    vector = (
        (_monster_stats(my_active, denom) if my_active and not same_monster else [0.0] * 6)
        + (_monster_stats(opp_active, denom) if opp_active and not same_monster else [0.0] * 6)
        + (my_hp_ratios + [0.0] * (Config.TEAM_SIZE - len(my_hp_ratios)))[: Config.TEAM_SIZE]
        + (opp_hp_ratios + [0.0] * (Config.TEAM_SIZE - len(opp_hp_ratios)))[: Config.TEAM_SIZE]
        + [
            my_alive / alive_norm,
            opp_alive / alive_norm,
            turn_ratio,
            float(my_active.status.name != "NONE" if my_active else 0),
            float(opp_active.status.name != "NONE" if opp_active else 0),
            1.0 if my_adv > 1.0 else (-1.0 if my_adv < 1.0 else 0.0),
            1.0 if opp_adv > 1.0 else (-1.0 if opp_adv < 1.0 else 0.0),
        ]
    )

    for move in move_slots(my_active):
        if move is None:
            vector.extend([0.0] * 4)
            continue
        damage = (
            DamageCalculator.expected_damage(my_active, opp_active, move) / opp_active.max_hp
            if opp_active and any(e["type"] == "damage" for e in move.effects)
            else 0.0
        )
        vector.extend(
            [min(2.0, damage), move.accuracy / 100, move.cooldown.remaining / 8, move.healing_power]
        )
    chart = TypeChart()
    vector.extend(
        chart.get_matchup_score(m, opp_active) / 4 if m.hp and opp_active else 0.0
        for m in my_team.monsters
    )
    return np.asarray(vector, dtype=np.float32)


