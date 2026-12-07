"""Breadth-wise beam pruning of an expectimax tree using real joint turns."""

from dataclasses import dataclass, field
from .base_enemy import BaseEnemyAI
from tuxemon_env_engine.strategies.search import terminal
from tuxemon_env_engine.strategies.search import Planner, BudgetExceeded, evaluate, settings


@dataclass
class _Node:
    state: object
    leaf: float = 0.0
    children: dict = field(default_factory=dict)


class BeamSearchAI(BaseEnemyAI):
    """Keep the best beam_width action branches at each frontier.

    Retain all sampled outcomes of each kept action, not only lucky hits.
    Unexpanded states retain their leaf evaluation.
    """

    def __init__(
        self, team, opponent_team, opponent_model=None, beam_width=4, depth=None, interleave=False
    ):
        super().__init__(team, opponent_team, opponent_model)
        self.interleave = interleave
        self.beam_width = beam_width
        self.depth = settings()["depth"] if depth is None else depth
        self.chance_samples = settings()["samples"]
        if self.beam_width < 1 or self.depth < 1:
            raise ValueError("beam_width and depth must be positive")

    def _value(self, node):
        if not node.children:
            return node.leaf
        return max(
            sum(self._value(child) for child in outcomes) / len(outcomes)
            for outcomes in node.children.values()
        )

    def select_action(self):
        planner = Planner(self)
        actions = planner.actions(planner.root)
        if self.interleave and len(actions) == 1:
            return planner.finish(self, actions[0])
        root = _Node(planner.root)
        frontier = [root]
        for depth in range(self.depth):
            candidates = []
            try:
                for node in frontier:
                    if terminal(node.state):
                        continue
                    children = {}
                    for action in planner.actions(node.state):
                        outcomes = []
                        for _ in range(self.chance_samples):
                            child = planner.step(
                                node.state, action, planner.sample_reply(node.state)
                            )
                            outcomes.append(_Node(child, evaluate(child, planner.side)))
                        children[action] = outcomes
                    node.children = children  # Publish only fully scored decisions.
                    if depth + 1 == self.depth:
                        continue
                    for outcomes in children.values():
                        score = sum(child.leaf for child in outcomes) / len(outcomes)
                        candidates.append((score, outcomes))
            except BudgetExceeded:
                break
            candidates.sort(key=lambda item: item[0], reverse=True)
            selected = [outcomes for _, outcomes in candidates[: self.beam_width]]
            if self.interleave:
                # Visit one outcome per retained command before its next outcome.
                frontier = [child for group in zip(*selected) for child in group]
            else:
                frontier = [child for outcomes in selected for child in outcomes]
            if not frontier:
                break
        best = actions[0]
        if root.children:
            best = max(
                root.children,
                key=lambda action: (
                    sum(self._value(child) for child in root.children[action])
                    / len(root.children[action])
                ),
            )
        return planner.finish(self, best)
