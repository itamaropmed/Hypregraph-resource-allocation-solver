"""
hyperscheduler.solvers.objective
=================================
Objective function framework.

The default objective maximises total priority weight Σ w_d.
Users can subclass ObjectiveFunction or pass a custom scoring callable.

Objective weights can blend:
  - demand priority          (w_demand)
  - resource preference      (w_resource)  — prefer high-affinity assignments
  - fill-rate bonus          (w_fill)      — reward dense paths
  - custom term              (w_custom)    — any user lambda
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

from hyperscheduler.paths.generator import AllocationPath


# ---------------------------------------------------------------------------
# Objective function
# ---------------------------------------------------------------------------

@dataclass
class ObjectiveWeights:
    """
    Blend weights for the composite objective.
    All weights are non-negative; they are normalised internally.
    """
    w_demand:   float = 1.0    # demand priority contribution
    w_resource: float = 0.0    # resource preference contribution
    w_fill:     float = 0.0    # path density / fill-rate bonus
    w_custom:   float = 0.0    # weight for a user-supplied extra term


class ObjectiveFunction:
    """
    Computes the scalar score of a single AllocationPath.

    Parameters
    ----------
    weights : ObjectiveWeights
        Blend coefficients.
    resource_preferences : dict[str, float]
        Optional map of resource_id → preference score (used for w_resource).
    custom_score_fn : callable | None
        A function (AllocationPath) → float for the custom term.
    """

    def __init__(
        self,
        weights: Optional[ObjectiveWeights] = None,
        resource_preferences: Optional[Dict[str, float]] = None,
        custom_score_fn: Optional[Callable[[AllocationPath], float]] = None,
    ):
        self.weights = weights or ObjectiveWeights()
        self.resource_preferences = resource_preferences or {}
        self.custom_score_fn = custom_score_fn

    # ------------------------------------------------------------------
    # Component scores
    # ------------------------------------------------------------------

    def demand_score(self, path: AllocationPath) -> float:
        """Σ w_d for all demands in the path."""
        return sum(n.demand.priority for n in path.nodes)

    def resource_score(self, path: AllocationPath) -> float:
        """Sum of preference scores for all assigned resources."""
        score = 0.0
        for node in path.nodes:
            for resource in node.assigned_resources.values():
                score += self.resource_preferences.get(resource.resource_id, 0.0)
        return score

    def fill_score(self, path: AllocationPath) -> float:
        """
        Density bonus: fraction of the root resource's availability
        that is actually utilised by this path.
        Higher → denser → better white-space compression.
        """
        if not path.nodes:
            return 0.0
        total_used = sum(n.duration for n in path.nodes)
        root_avail = sum(
            w.duration for w in path.root_resource.available_windows
        )
        if root_avail == 0:
            return 0.0
        return total_used / root_avail

    def custom_score(self, path: AllocationPath) -> float:
        if self.custom_score_fn is None:
            return 0.0
        return self.custom_score_fn(path)

    # ------------------------------------------------------------------
    # Composite score
    # ------------------------------------------------------------------

    def __call__(self, path: AllocationPath) -> float:
        """Return the weighted composite score of *path*."""
        w = self.weights
        total_weight = w.w_demand + w.w_resource + w.w_fill + w.w_custom
        if total_weight == 0:
            return 0.0

        score = (
            w.w_demand   * self.demand_score(path) +
            w.w_resource * self.resource_score(path) +
            w.w_fill     * self.fill_score(path) +
            w.w_custom   * self.custom_score(path)
        )
        return score

    @classmethod
    def default(cls) -> "ObjectiveFunction":
        """Pure demand-priority maximisation (paper default)."""
        return cls(weights=ObjectiveWeights(w_demand=1.0))

    @classmethod
    def from_lambda(
        cls,
        fn: Callable[[AllocationPath], float],
    ) -> "ObjectiveFunction":
        """Wrap a user-supplied scoring function as the sole objective."""
        return cls(
            weights=ObjectiveWeights(w_custom=1.0),
            custom_score_fn=fn,
        )
