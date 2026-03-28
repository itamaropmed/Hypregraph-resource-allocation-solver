"""
hyperscheduler.paths.generator
================================
Phase 1 of the hypergraph framework: feasible allocation path generation.

A path π is rooted at a primary resource r ∈ R_1 and contains a sequence
of demand nodes satisfying all constraints in C.  For group demands a
GroupPath collects [cap_min, cap_max] member demands into a shared slot.

The PathGenerator samples a diverse *bank* of paths of size ≤ bank_size,
using several diversification strategies to cover the solution space.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from hyperscheduler.core.models import (
    Demand, GroupDemand, Resource, ScheduledNode, TimeWindow,
)
from hyperscheduler.core.constraints import ConstraintGroup


# ---------------------------------------------------------------------------
# Path data structure
# ---------------------------------------------------------------------------

@dataclass
class AllocationPath:
    """
    A complete, pre-validated allocation path π.

    Attributes
    ----------
    path_id : str
        Unique identifier.
    root_resource : Resource
        The primary (tier-1) resource this path is anchored to.
    nodes : list[ScheduledNode]
        Demand nodes in chronological order.
    total_weight : float
        Σ w_d for all demands in this path — used as the vertex weight
        in the hypergraph MWIS formulation.
    path_type : str
        "individual" | "group"
    group_demand : GroupDemand | None
        The group demand object if path_type == "group".
    """
    path_id: str
    root_resource: Resource
    nodes: List[ScheduledNode]
    total_weight: float
    path_type: str = "individual"
    group_demand: Optional[GroupDemand] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def demand_ids(self) -> Set[str]:
        return {n.demand.demand_id for n in self.nodes}

    @property
    def resource_usage(self) -> List[Tuple[Resource, TimeWindow]]:
        """List of (resource, window) pairs — used for conflict detection."""
        usage = []
        for node in self.nodes:
            tw = TimeWindow(node.start_time, node.end_time)
            for resource in node.assigned_resources.values():
                usage.append((resource, tw))
        return usage

    def __repr__(self):
        return (f"AllocationPath(id={self.path_id[:8]}, "
                f"root={self.root_resource.name!r}, "
                f"nodes={len(self.nodes)}, "
                f"weight={self.total_weight:.2f}, "
                f"type={self.path_type!r})")


# ---------------------------------------------------------------------------
# Resource assignment helper
# ---------------------------------------------------------------------------

def _find_compatible_resources(
    demand: Demand,
    resources_by_tier: Dict[int, List[Resource]],
    existing_nodes: List[ScheduledNode],
    start_time: float,
    constraints: ConstraintGroup,
    horizon: float,
    fixed_tier1: Optional[Resource] = None,
) -> Optional[Dict[int, Resource]]:
    """
    Try to find a valid resource assignment for *demand* at *start_time*.
    Returns dict {tier: resource} or None if no valid assignment exists.

    Parameters
    ----------
    fixed_tier1 : Resource | None
        If provided, the tier-1 resource is pre-fixed (path root).
    """
    tiers = sorted(resources_by_tier.keys())
    assignment: Dict[int, Resource] = {}

    for tier in tiers:
        eligible_ids = demand.eligible_resources.get(tier, set())
        candidates = resources_by_tier[tier]

        if tier == 1 and fixed_tier1 is not None:
            candidates = [fixed_tier1]

        # Filter by eligibility
        if eligible_ids:
            candidates = [r for r in candidates if r.resource_id in eligible_ids]

        # Filter by affinity with already-chosen resources
        if assignment:
            chosen_ids = {r.resource_id for r in assignment.values()}
            filtered = []
            for r in candidates:
                if r.affinity_ids and not chosen_ids.issubset(r.affinity_ids):
                    continue
                filtered.append(r)
            candidates = filtered

        # Shuffle for diversity
        candidates = list(candidates)
        random.shuffle(candidates)

        found = False
        for candidate in candidates:
            trial = {**assignment, tier: candidate}
            if constraints.check_node(demand, start_time, trial,
                                       existing_nodes, horizon):
                assignment[tier] = candidate
                found = True
                break

        if not found:
            return None

    return assignment if assignment else None


# ---------------------------------------------------------------------------
# Path generator
# ---------------------------------------------------------------------------

class PathGenerator:
    """
    Generates a bank of feasible allocation paths.

    Parameters
    ----------
    resources_by_tier : dict[int, list[Resource]]
        All resources partitioned by tier.
    demands : list[Demand]
        All demand elements (individual + group).
    constraints : ConstraintGroup
        Active constraint group C.
    horizon : float
        Scheduling time horizon T.
    time_step : float
        Granularity for trying start times (e.g. 15-min slots → 0.25).
    seed : int | None
        Random seed for reproducibility.
    """

    def __init__(
        self,
        resources_by_tier: Dict[int, List[Resource]],
        demands: List[Demand],
        constraints: ConstraintGroup,
        horizon: float,
        time_step: float = 1.0,
        seed: Optional[int] = None,
    ):
        self.resources_by_tier = resources_by_tier
        self.demands = demands
        self.individual_demands = [d for d in demands
                                    if not isinstance(d, GroupDemand)]
        self.group_demands = [d for d in demands
                               if isinstance(d, GroupDemand)]
        self.constraints = constraints
        self.horizon = horizon
        self.time_step = time_step
        if seed is not None:
            random.seed(seed)

        # Build lookup
        self._demand_by_id: Dict[str, Demand] = {d.demand_id: d for d in demands}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_bank(
        self,
        bank_size: int,
        strategy: str = "mixed",
        verbose: bool = False,
    ) -> List[AllocationPath]:
        """
        Generate up to *bank_size* diverse feasible paths.

        Strategies
        ----------
        "greedy"   — always pick highest-priority demand next
        "random"   — random demand ordering
        "mixed"    — alternates between greedy and random (recommended)
        "diverse"  — actively penalises reuse of already-covered demands
        """
        paths: List[AllocationPath] = []
        primary_resources = self.resources_by_tier.get(1, [])
        if not primary_resources:
            raise ValueError("No tier-1 (primary) resources found.")

        start_wall = time.perf_counter()
        attempts = 0
        max_attempts = bank_size * 20

        while len(paths) < bank_size and attempts < max_attempts:
            attempts += 1
            root = random.choice(primary_resources)

            strat = self._pick_strategy(strategy, attempts)

            # Try individual path
            path = self._build_individual_path(root, strat, paths, verbose)
            if path and path.nodes:
                paths.append(path)
                if verbose:
                    print(f"  [PathGen] +individual path {len(paths)}/{bank_size} "
                          f"(root={root.name}, nodes={len(path.nodes)}, "
                          f"w={path.total_weight:.1f})")

        # Now generate group paths
        for gd in self.group_demands:
            group_paths = self._build_group_paths(gd, bank_size=max(1, bank_size // 5))
            paths.extend(group_paths)
            if verbose:
                print(f"  [PathGen] +{len(group_paths)} group paths "
                      f"for GroupDemand {gd.name!r}")

        elapsed = time.perf_counter() - start_wall
        if verbose:
            print(f"  [PathGen] Bank complete: {len(paths)} paths in {elapsed:.2f}s")

        return paths

    # ------------------------------------------------------------------
    # Individual path construction
    # ------------------------------------------------------------------

    def _build_individual_path(
        self,
        root: Resource,
        strategy: str,
        existing_paths: List[AllocationPath],
        verbose: bool,
    ) -> Optional[AllocationPath]:
        """Build one individual path rooted at *root*."""
        import uuid

        nodes: List[ScheduledNode] = []
        current_time = 0.0
        remaining_demands = list(self.individual_demands)
        random.shuffle(remaining_demands)

        # Diversity: deprioritise demands already well-covered
        if strategy == "diverse" and existing_paths:
            coverage = self._demand_coverage(existing_paths)
            remaining_demands.sort(
                key=lambda d: (coverage.get(d.demand_id, 0),
                               -d.priority if strategy != "random" else random.random())
            )
        elif strategy == "greedy":
            remaining_demands.sort(key=lambda d: -d.priority)

        for demand in remaining_demands:
            if current_time >= self.horizon:
                break

            placed = False
            # Try candidate start times from current_time onward
            t = current_time
            while t + demand.duration <= self.horizon:
                assignment = _find_compatible_resources(
                    demand,
                    self.resources_by_tier,
                    nodes,
                    t,
                    self.constraints,
                    self.horizon,
                    fixed_tier1=root,
                )
                if assignment is not None:
                    node = ScheduledNode(
                        demand=demand,
                        start_time=t,
                        end_time=t + demand.effective_duration(),
                        assigned_resources=assignment,
                    )
                    nodes.append(node)
                    current_time = t + demand.effective_duration()
                    placed = True
                    break
                t += self.time_step

        if not nodes:
            return None

        if not self.constraints.check_path_complete(nodes):
            return None

        total_w = sum(n.demand.priority for n in nodes)
        return AllocationPath(
            path_id=str(uuid.uuid4()),
            root_resource=root,
            nodes=nodes,
            total_weight=total_w,
            path_type="individual",
        )

    # ------------------------------------------------------------------
    # Group path construction
    # ------------------------------------------------------------------

    def _build_group_paths(
        self,
        group_demand: GroupDemand,
        bank_size: int = 5,
    ) -> List[AllocationPath]:
        """
        Build group paths for *group_demand*.

        A group path represents the group slot itself placed at a specific
        time on a primary resource, with a selected subset of member
        patient demands assigned to the same slot.
        """
        import uuid

        primary_resources = self.resources_by_tier.get(1, [])
        member_demands = [
            self._demand_by_id[mid]
            for mid in group_demand.member_demand_ids
            if mid in self._demand_by_id
        ]

        paths: List[AllocationPath] = []
        attempts = 0
        max_attempts = bank_size * 15

        while len(paths) < bank_size and attempts < max_attempts:
            attempts += 1
            root = random.choice(primary_resources)

            # Find a valid start time for the group slot
            t = 0.0
            slot_placed = False
            while t + group_demand.duration <= self.horizon:
                assignment = _find_compatible_resources(
                    group_demand,
                    self.resources_by_tier,
                    [],
                    t,
                    self.constraints,
                    self.horizon,
                    fixed_tier1=root,
                )
                if assignment is not None:
                    slot_placed = True
                    break
                t += self.time_step

            if not slot_placed:
                continue

            # Select member subset: randomise, then take [cap_min, cap_max]
            shuffled_members = list(member_demands)
            random.shuffle(shuffled_members)
            n_members = random.randint(
                group_demand.cap_min,
                min(group_demand.cap_max, len(shuffled_members))
            )
            if len(shuffled_members) < group_demand.cap_min:
                continue   # not enough eligible members

            selected_members = shuffled_members[:n_members]

            # Build nodes: group slot node + one node per member
            group_node = ScheduledNode(
                demand=group_demand,
                start_time=t,
                end_time=t + group_demand.effective_duration(),
                assigned_resources=assignment,
            )
            member_nodes = []
            for member in selected_members:
                member_node = ScheduledNode(
                    demand=member,
                    start_time=t,
                    end_time=t + group_demand.duration,   # members share the slot duration
                    assigned_resources=assignment,         # same room/provider
                )
                member_nodes.append(member_node)

            all_nodes = [group_node] + member_nodes

            if not self.constraints.check_path_complete(all_nodes):
                continue

            total_w = group_demand.priority + sum(m.priority for m in selected_members)
            path = AllocationPath(
                path_id=str(uuid.uuid4()),
                root_resource=root,
                nodes=all_nodes,
                total_weight=total_w,
                path_type="group",
                group_demand=group_demand,
                metadata={"n_members": n_members},
            )
            paths.append(path)

        return paths

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _pick_strategy(self, base_strategy: str, iteration: int) -> str:
        if base_strategy == "mixed":
            strategies = ["greedy", "random", "diverse", "random"]
            return strategies[iteration % len(strategies)]
        return base_strategy

    def _demand_coverage(
        self, paths: List[AllocationPath]
    ) -> Dict[str, int]:
        """Count how many paths already cover each demand ID."""
        coverage: Dict[str, int] = {}
        for p in paths:
            for did in p.demand_ids:
                coverage[did] = coverage.get(did, 0) + 1
        return coverage
