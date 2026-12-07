"""One-turn expected-value baseline using the same engine as deeper planners."""

from .beam_ai import BeamSearchAI
from tuxemon_env_engine.strategies.search import Planner, evaluate


class GreedyAI(BeamSearchAI):
    def __init__(self, team, opponent_team, opponent_model=None):
        super().__init__(team, opponent_team, opponent_model, beam_width=1, depth=1)


class DirectGreedyAI(GreedyAI):
    """Score one turn per sample directly, optionally sharing reply and chance draws."""

    def __init__(self, *args, paired=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.paired = paired

    def select_action(self):
        planner = Planner(self)
        state = planner.root
        actions = planner.actions(state)
        samples = min(self.chance_samples, planner.limit // len(actions))
        if len(actions) == 1 or samples == 0:
            return planner.finish(self, actions[0])

        def sample():
            return planner.sample_reply(state), planner.rng.getrandbits(64)

        paired = [sample() for _ in range(samples)] if self.paired else None

        def score(action):
            trials = paired if paired is not None else (sample() for _ in range(samples))
            return sum(
                evaluate(planner.step(state, action, reply, seed), planner.side)
                for reply, seed in trials
            )

        return planner.finish(self, max(actions, key=score))
