"""Six deterministic endgames with exhaustive opening labels."""
import random
from .session import chance
from tuxemon_env_engine.core.damage_calculator import DamageCalculator
from tuxemon_env_engine.engine.adapters import Monster as Host, Technique
from tuxemon_env_engine.engine.battle import BattleSimulator
from tuxemon_env_engine.engine.context import COEFF_DAMAGE
from tuxemon_env_engine.engine.schema import TargetType
from tuxemon_env_engine.engine.upstream.formula import speed_monster
from tuxemon_env_engine.models.base_models import Monster, Move
from tuxemon_env_engine.models.team import Team
from tuxemon_env_engine.strategies.search import action_key, legal_actions, settings, transition

def describe_command(team, action):
    if action is None:
        return "wait"
    if action.is_switch:
        return f"switch to {team.monsters[action.switch_index].name}"
    return action.move.slug


TURN_CAP = 10
POLICY_SEEDS = (101, 211, 307, 401, 503, 601)
# HP, max HP, opponent HP, strike damage/recharge, heal amount/recharge,
# beam damage, opponent damage, and the paired starting Beam timers.
LAYOUTS = {
    "Short gap": (60, 90, 170, (50, 3), (40, 2), 80, 30, (2, 3)),
    "Horizon edge": (50, 80, 140, (50, 2), (30, 3), 80, 20, (3, 4)),
    "Weak strike": (60, 110, 80, (10, 4), (40, 4), 60, 20, (3, 4)),
}


def damage_move(slug, damage, recharge):
    return Move(
        slug,
        (damage + 0.001) / (COEFF_DAMAGE + 50),
        "normal",
        100,
        "reliable",
        slug=slug,
        recharge=recharge,
        effects=[{"type": "damage"}],
    )


def make_puzzle(layout, timer):
    hp, max_hp, enemy_hp, strike, mend, beam, enemy_hit, _ = LAYOUTS[layout]
    heal, heal_recharge = mend
    moves = [
        damage_move("strike", *strike),
        Move(
            "mend",
            0,
            "normal",
            100,
            "special",
            slug="mend",
            recharge=heal_recharge,
            healing_power=(heal - COEFF_DAMAGE + 0.001) / 50,
            target={kind.value: kind == TargetType.OWN_MONSTER for kind in TargetType},
            effects=[{"type": "healing"}],
        ),
        damage_move("beam", beam, 4),
    ]
    actor = Monster("Active", hp, max_hp, 100, 100, 100, 100, 200, "normal", moves)
    enemy = Monster(
        "Opponent",
        enemy_hp,
        enemy_hp,
        100,
        100,
        100,
        100,
        50,
        "normal",
        [damage_move("pressure", enemy_hit, 1)],
    )

    def party(active, label):
        bench = [
            Monster(f"{label} bench {i}", 0, 100, 100, 100, 100, 100, 50, "normal", [])
            for i in (1, 2)
        ]
        return Team([active, *bench], label)

    with chance(random.Random(0)):
        battle = BattleSimulator(party(actor, "A"), party(enemy, "B"))
    # The timer is set after the first decision preparation so this is the
    # visible remaining count at the root. Both paired snapshots have this rule.
    moves[2].cooldown.remaining = timer
    enemy_speed = speed_monster(Host(enemy), Technique(enemy.moves[0]))
    assert all(speed_monster(Host(actor), Technique(move)) > enemy_speed for move in moves)
    for move, damage in ((moves[0], strike[0]), (moves[2], beam)):
        assert DamageCalculator.calculate(actor, enemy, move)[0] == damage
    assert DamageCalculator.calculate(enemy, actor, enemy.moves[0])[0] == enemy_hit
    return battle


def next_state(battle, action):
    (reply,) = legal_actions(battle.team2)
    return transition(battle, 0, action_key(action), action_key(reply), seed=0, sample_hidden=True)


def state_key(battle):
    # These constructed puzzles have no statuses, items, switches, RNG-dependent
    # effects or speed ties. HP, timers and elapsed turns determine future play.
    return (battle.turn,) + tuple(
        (team.monsters[0].hp, tuple(m.cooldown.remaining for m in team.monsters[0].moves))
        for team in (battle.team1, battle.team2)
    )


def reference(battle):
    """Exhaust legal first moves and optimal continuation against the only enemy reply."""
    memo = {}

    def solve(state):
        # Wins outrank draws and losses. Within wins, prefer earlier endings;
        # within losses, prefer later endings. Return the principal line too.
        if state.team2.is_defeated():
            return (1, 1 - state.turn), []
        if state.team1.is_defeated():
            return (-1, state.turn - 1), []
        if state.turn > TURN_CAP:
            return (0, 0), []
        key = state_key(state)
        if key not in memo:
            memo[key] = max(
                (value_after(state, a) for a in legal_actions(state.team1)),
                key=lambda entry: entry[0],
            )
        return memo[key]

    def value_after(state, action):
        score, line = solve(next_state(state, action))
        return score, [describe_command(state.team1, action), *line]

    results = {
        describe_command(battle.team1, action): value_after(battle, action)
        for action in legal_actions(battle.team1)
    }
    best_score = max(result[0] for result in results.values())
    best = [name for name, (score, _) in results.items() if score == best_score]
    return dict(
        best=best,
        moves={name: dict(outcome=score[0], line=line) for name, (score, line) in results.items()},
    )


