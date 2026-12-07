"""Policy evaluation from shared fixtures, exact puzzle positions and replay forks."""
from random import Random
from time import perf_counter_ns

from .agents import SEARCH, choose
from .planning import sample_consistent_state
from .session import PLAYERS, Session, observe, outcome


def decision(session, name, side, rng):
    start = perf_counter_ns()
    obs = observe(session.battle, side)
    if callable(name):
        # Supply a lazy planning root so a policy-only entry pays no cloning cost.
        def planning_root():
            return sample_consistent_state(session, PLAYERS[side], rng)
        index, transitions = name(obs, side, rng, planning_root)
    else:
        root = sample_consistent_state(session, PLAYERS[side], rng) if name in SEARCH else None
        index, transitions = choose(name, obs, side, rng, root)
    return index, transitions, perf_counter_ns() - start


def finish(session, names, streams):
    """Continue an evaluator-owned session and retain per-seat decision/engine costs."""
    turns = 0
    time_ns, calls, engine_ns = [0, 0], [0, 0], 0
    while not session.done:
        actions = {}
        for side, p in enumerate(PLAYERS):
            actions[p], n, elapsed = decision(session, names[side], side, streams[side])
            calls[side] += n
            time_ns[side] += elapsed
        start = perf_counter_ns()
        session.step(actions)
        engine_ns += perf_counter_ns() - start
        turns += 1
    return outcome(session.battle), turns, calls, time_ns, engine_ns


def full_battle(roster_seed, seed, names, *, level=50, teams=None):
    state = Session(roster_seed, seed, "test", level=level, teams=teams)
    return finish(state, names, [Random(seed+1), Random(seed+2)])


def replay_intervention(session, commands, names, continuation_seed):
    """Paired one-command interventions with identical future policy and engine streams."""
    results = []
    for joint in commands:
        branch = session.clone_true_state()
        branch.step(joint)
        results.append(finish(branch, names, [Random(continuation_seed+i) for i in (0, 1)])[0])
    return results


def recharge_endgames(seed):
    from .agents import NAMES
    from .puzzles import LAYOUTS, TURN_CAP, describe_command, make_puzzle, reference
    from .session import legal_slots
    records = []
    for layout, config in LAYOUTS.items():
        for timer in config[-1]:
            battle = make_puzzle(layout, timer)
            best = reference(battle)["best"]
            session = Session.from_position(battle, seed, TURN_CAP)
            for name in NAMES:
                index, _, _ = decision(session, name, 0, Random(seed))
                move = describe_command(battle.team1, legal_slots(battle, 0)[index])
                records.append((layout, timer, name, int(move in best)))
    return records

