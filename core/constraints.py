"""
hyperscheduler.core.constraints
================================
Constraint framework.

Users subclass ``Constraint`` to define any domain-specific rule.
Built-in constraints cover the most common natural and problem-based
restrictions described in the paper (C_nat ∪ C_prob).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from hyperscheduler.core.models import Demand, Resource, ScheduledNode, TimeWindow


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class Constraint(ABC):
    """
    Base class for all scheduling constraints.

    Every constraint must implement ``check_node`` which validates
    whether a proposed (demand, start_time, resource_assignment) triple
    can legally be appended to a partially-built path.

    Optionally override ``check_path_complete`` for rules that only
    make sense once a full path is assembled.
    """

    name: str = "UnnamedConstraint"
    category: str = "problem"   # "natural" | "problem"

    @abstractmethod
    def check_node(
        self,
        demand: "Demand",
        start_time: float,
        assigned_resources: Dict[int, "Resource"],
        existing_nodes: List["ScheduledNode"],
        horizon: float,
    ) -> bool:
        """
        Return True iff placing *demand* at *start_time* with
        *assigned_resources* is locally feasible given already-placed nodes.
        """

    def check_path_complete(
        self,
        nodes: List["ScheduledNode"],
    ) -> bool:
        """Optional whole-path validation.  Default: always OK."""
        return True

    def __repr__(self):
        return f"{self.__class__.__name__}(category={self.category!r})"


# ---------------------------------------------------------------------------
# Natural constraints  (C_nat)
# ---------------------------------------------------------------------------

class NoDoubleBookingConstraint(Constraint):
    """
    C_nat: An exclusive resource (capacity=1) cannot be used by two
    overlapping demands simultaneously.
    """
    name = "NoDoubleBooking"
    category = "natural"

    def check_node(self, demand, start_time, assigned_resources,
                   existing_nodes, horizon):
        end_time = start_time + demand.effective_duration()
        for node in existing_nodes:
            for tier, resource in assigned_resources.items():
                if resource.capacity > 1:
                    continue  # shared resource — skip
                node_resource = node.assigned_resources.get(tier)
                if node_resource is None or node_resource != resource:
                    continue
                # Same exclusive resource — check temporal overlap
                if start_time < node.end_time and end_time > node.start_time:
                    return False
        return True


class WithinHorizonConstraint(Constraint):
    """
    C_nat: Every demand must start and end within [0, horizon).
    """
    name = "WithinHorizon"
    category = "natural"

    def check_node(self, demand, start_time, assigned_resources,
                   existing_nodes, horizon):
        end_time = start_time + demand.effective_duration()
        return start_time >= 0 and end_time <= horizon


class ResourceAvailabilityConstraint(Constraint):
    """
    C_nat: The demand's full duration must fall inside each assigned
    resource's availability windows (respects breaks automatically
    because breaks shrink the windows).
    """
    name = "ResourceAvailability"
    category = "natural"

    def check_node(self, demand, start_time, assigned_resources,
                   existing_nodes, horizon):
        from hyperscheduler.core.models import TimeWindow
        window = TimeWindow(start_time, start_time + demand.duration)
        return all(r.is_available(window) for r in assigned_resources.values())


class EarliestStartConstraint(Constraint):
    """C_nat: Demand cannot start before its release time."""
    name = "EarliestStart"
    category = "natural"

    def check_node(self, demand, start_time, assigned_resources,
                   existing_nodes, horizon):
        return start_time >= demand.earliest_start


class DeadlineConstraint(Constraint):
    """C_nat: Demand must finish by its deadline (latest_end)."""
    name = "Deadline"
    category = "natural"

    def check_node(self, demand, start_time, assigned_resources,
                   existing_nodes, horizon):
        if demand.latest_end is None:
            return True
        return start_time + demand.duration <= demand.latest_end


# ---------------------------------------------------------------------------
# Problem-based constraints  (C_prob)
# ---------------------------------------------------------------------------

class EligibleResourceConstraint(Constraint):
    """
    C_prob: Each demand defines eligible resource sets per tier.
    If eligible_resources[tier] is non-empty, the assigned resource
    must appear in that set.
    """
    name = "EligibleResource"
    category = "problem"

    def check_node(self, demand, start_time, assigned_resources,
                   existing_nodes, horizon):
        for tier, resource in assigned_resources.items():
            eligible = demand.eligible_resources.get(tier, set())
            if eligible and resource.resource_id not in eligible:
                return False
        return True


class AffinityConstraint(Constraint):
    """
    C_prob: Resources may declare affinity sets.
    If resource A has affinity_ids defined, it can only be paired
    with resources whose IDs appear in affinity_ids.
    """
    name = "Affinity"
    category = "problem"

    def check_node(self, demand, start_time, assigned_resources,
                   existing_nodes, horizon):
        resources = list(assigned_resources.values())
        for i, r1 in enumerate(resources):
            if not r1.affinity_ids:
                continue   # no restriction declared
            for r2 in resources:
                if r1 == r2:
                    continue
                if r2.resource_id not in r1.affinity_ids:
                    return False
        return True


class MinimumBufferConstraint(Constraint):
    """
    C_prob: After a demand finishes (including its own buffer_after),
    a shared resource must not be re-used for at least *extra_buffer*
    additional time units (e.g. provider transit time).
    """
    name = "MinimumBuffer"
    category = "problem"

    def __init__(self, extra_buffer: float = 0.0):
        self.extra_buffer = extra_buffer

    def check_node(self, demand, start_time, assigned_resources,
                   existing_nodes, horizon):
        for node in existing_nodes:
            for tier, resource in assigned_resources.items():
                node_resource = node.assigned_resources.get(tier)
                if node_resource != resource:
                    continue
                required_gap = node.end_time + self.extra_buffer
                if start_time < required_gap:
                    return False
        return True


class ShiftBoundaryConstraint(Constraint):
    """
    C_prob: Tasks must start and end within a predefined operational shift.
    Pass a list of TimeWindow objects defining valid shift periods.
    """
    name = "ShiftBoundary"
    category = "problem"

    def __init__(self, shifts: List["TimeWindow"]):
        self.shifts = shifts

    def check_node(self, demand, start_time, assigned_resources,
                   existing_nodes, horizon):
        from hyperscheduler.core.models import TimeWindow
        end_time = start_time + demand.duration
        task_window = TimeWindow(start_time, end_time)
        return any(
            s.start <= task_window.start and task_window.end <= s.end
            for s in self.shifts
        )


class MaxDailyLoadConstraint(Constraint):
    """
    C_prob: A resource cannot be scheduled for more than *max_hours*
    total duration per day (defined as a time window).
    """
    name = "MaxDailyLoad"
    category = "problem"

    def __init__(self, max_duration: float, day_window: "TimeWindow"):
        self.max_duration = max_duration
        self.day_window = day_window

    def check_node(self, demand, start_time, assigned_resources,
                   existing_nodes, horizon):
        end_time = start_time + demand.duration
        if not (self.day_window.start <= start_time
                and end_time <= self.day_window.end):
            return True   # outside this day — not our concern

        for tier, resource in assigned_resources.items():
            used = sum(
                node.duration
                for node in existing_nodes
                if node.assigned_resources.get(tier) == resource
                and self.day_window.start <= node.start_time < self.day_window.end
            )
            if used + demand.duration > self.max_duration:
                return False
        return True


class GroupCapacityConstraint(Constraint):
    """
    C_prob (group demands): The number of member demands scheduled within
    a group path must satisfy [cap_min, cap_max].
    Applied at path-completion time only.
    """
    name = "GroupCapacity"
    category = "problem"

    def check_node(self, demand, start_time, assigned_resources,
                   existing_nodes, horizon):
        return True   # enforced at path level

    def check_path_complete(self, nodes):
        from hyperscheduler.core.models import GroupDemand
        for node in nodes:
            if isinstance(node.demand, GroupDemand):
                group = node.demand
                member_count = sum(
                    1 for n in nodes
                    if n.demand.demand_id in group.member_demand_ids
                )
                if not (group.cap_min <= member_count <= group.cap_max):
                    return False
        return True


# ---------------------------------------------------------------------------
# Constraint registry / group
# ---------------------------------------------------------------------------

class ConstraintGroup:
    """
    Container for all active constraints.
    Mirrors C = C_nat ∪ C_prob from the paper.
    """

    def __init__(self):
        self._constraints: List[Constraint] = []

    @classmethod
    def default(cls) -> "ConstraintGroup":
        """Standard natural constraints every schedule should obey."""
        cg = cls()
        cg.add(NoDoubleBookingConstraint())
        cg.add(WithinHorizonConstraint())
        cg.add(ResourceAvailabilityConstraint())
        cg.add(EarliestStartConstraint())
        cg.add(DeadlineConstraint())
        cg.add(EligibleResourceConstraint())
        cg.add(AffinityConstraint())
        return cg

    def add(self, constraint: Constraint) -> "ConstraintGroup":
        self._constraints.append(constraint)
        return self   # fluent API

    def remove(self, name: str) -> "ConstraintGroup":
        self._constraints = [c for c in self._constraints if c.name != name]
        return self

    @property
    def constraints(self) -> List[Constraint]:
        return list(self._constraints)

    def check_node(self, demand, start_time, assigned_resources,
                   existing_nodes, horizon) -> bool:
        return all(
            c.check_node(demand, start_time, assigned_resources,
                         existing_nodes, horizon)
            for c in self._constraints
        )

    def check_path_complete(self, nodes) -> bool:
        return all(c.check_path_complete(nodes) for c in self._constraints)

    def natural_constraints(self) -> List[Constraint]:
        return [c for c in self._constraints if c.category == "natural"]

    def problem_constraints(self) -> List[Constraint]:
        return [c for c in self._constraints if c.category == "problem"]

    def __repr__(self):
        names = [c.name for c in self._constraints]
        return f"ConstraintGroup({names})"
