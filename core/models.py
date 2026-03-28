"""
hyperscheduler.core.models
==========================
Foundational data classes for the hypergraph scheduling framework.
All domain objects (Resource, Demand, GroupDemand, TimeWindow, etc.)
are defined here as clean, immutable-friendly dataclasses.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Time primitives
# ---------------------------------------------------------------------------

@dataclass
class TimeWindow:
    """A continuous half-open interval [start, end) in arbitrary time units."""
    start: float
    end: float

    def __post_init__(self):
        if self.end <= self.start:
            raise ValueError(f"TimeWindow end ({self.end}) must be > start ({self.start})")

    @property
    def duration(self) -> float:
        return self.end - self.start

    def overlaps(self, other: "TimeWindow") -> bool:
        return self.start < other.end and other.start < self.end

    def contains(self, t: float) -> bool:
        return self.start <= t < self.end

    def __repr__(self):
        return f"[{self.start}, {self.end})"


# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------

@dataclass
class Resource:
    """
    A single schedulable resource belonging to tier R_i.

    Parameters
    ----------
    resource_id : str
        Unique identifier (auto-generated if not supplied).
    tier : int
        Hierarchy index i ∈ {1, 2, …, k}.  Tier-1 resources are primary
        (rooms, bays, etc.); higher tiers are secondary (providers, tools…).
    name : str
        Human-readable label.
    available_windows : list[TimeWindow]
        Contiguous intervals during which this resource may be scheduled.
        Breaks are modelled by *gaps* between consecutive windows.
    capacity : int
        Number of simultaneous users (default 1 → exclusive resource).
        Set > 1 for resources that can serve multiple demands at once.
    attributes : dict
        Arbitrary domain metadata (e.g. {"specialty": "ortho"}).
    affinity_ids : set[str]
        IDs of resources in other tiers that this resource is compatible with.
        Empty set means compatible with everything.
    """
    name: str
    tier: int
    available_windows: List[TimeWindow] = field(default_factory=list)
    capacity: int = 1
    attributes: Dict[str, Any] = field(default_factory=dict)
    affinity_ids: Set[str] = field(default_factory=set)
    resource_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    # ------------------------------------------------------------------
    # Availability helpers
    # ------------------------------------------------------------------

    def is_available(self, window: TimeWindow) -> bool:
        """Return True iff *window* falls entirely inside an available window."""
        return any(
            aw.start <= window.start and window.end <= aw.end
            for aw in self.available_windows
        )

    def available_at(self, t: float) -> bool:
        return any(w.contains(t) for w in self.available_windows)

    def add_break(self, break_window: TimeWindow) -> None:
        """
        Split existing availability windows around a break.
        Modifies available_windows in place.
        """
        new_windows: List[TimeWindow] = []
        for w in self.available_windows:
            if not w.overlaps(break_window):
                new_windows.append(w)
            else:
                if w.start < break_window.start:
                    new_windows.append(TimeWindow(w.start, break_window.start))
                if break_window.end < w.end:
                    new_windows.append(TimeWindow(break_window.end, w.end))
        self.available_windows = new_windows

    def __hash__(self):
        return hash(self.resource_id)

    def __eq__(self, other):
        return isinstance(other, Resource) and self.resource_id == other.resource_id

    def __repr__(self):
        return f"Resource(name={self.name!r}, tier={self.tier}, id={self.resource_id[:8]})"


# ---------------------------------------------------------------------------
# Demands
# ---------------------------------------------------------------------------

@dataclass
class Demand:
    """
    A single non-preemptable task that must be scheduled.

    Parameters
    ----------
    name : str
        Human-readable label.
    duration : float
        Required continuous processing time p_d > 0.
    priority : float
        Weight w_d used in the objective Σ w_d.  Higher = more important.
    eligible_resources : dict[int, set[str]]
        Maps tier → set of resource IDs that can serve this demand.
        Empty set for a tier means *any* resource of that tier is eligible.
    earliest_start : float
        Release time; the task cannot begin before this point.
    latest_end : float | None
        Deadline; if None the horizon T is used.
    buffer_after : float
        Mandatory idle time after this demand completes (e.g. room turnover).
    attributes : dict
        Arbitrary metadata.
    demand_id : str
        Auto-generated unique key.
    """
    name: str
    duration: float
    priority: float = 1.0
    eligible_resources: Dict[int, Set[str]] = field(default_factory=dict)
    earliest_start: float = 0.0
    latest_end: Optional[float] = None
    buffer_after: float = 0.0
    attributes: Dict[str, Any] = field(default_factory=dict)
    demand_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    # demand_type tag — subclasses override this
    demand_type: str = field(default="individual", init=False)

    def effective_duration(self) -> float:
        """Duration including the mandatory post-buffer."""
        return self.duration + self.buffer_after

    def __hash__(self):
        return hash(self.demand_id)

    def __eq__(self, other):
        return isinstance(other, Demand) and self.demand_id == other.demand_id

    def __repr__(self):
        return (f"Demand(name={self.name!r}, dur={self.duration}, "
                f"pri={self.priority}, id={self.demand_id[:8]})")


@dataclass
class GroupDemand(Demand):
    """
    A group-treatment demand: one room + one provider, shared by
    [cap_min, cap_max] individual patient-demand elements simultaneously.

    The group slot is only valid if at least cap_min patients are assigned
    to it and at most cap_max patients occupy it.

    Parameters
    ----------
    cap_min : int
        Minimum number of participants for the session to run.
    cap_max : int
        Maximum number of participants (room / safety limit).
    member_demand_ids : set[str]
        Demand IDs of the individual patient demands that are *candidates*
        to join this group session.  The solver decides which subset
        actually participates (subject to capacity constraints).
    """
    cap_min: int = 1
    cap_max: int = 1
    member_demand_ids: Set[str] = field(default_factory=set)

    def __post_init__(self):
        object.__setattr__(self, "demand_type", "group")
        if self.cap_min < 1:
            raise ValueError("cap_min must be >= 1")
        if self.cap_max < self.cap_min:
            raise ValueError("cap_max must be >= cap_min")

    def __repr__(self):
        return (f"GroupDemand(name={self.name!r}, dur={self.duration}, "
                f"cap=[{self.cap_min},{self.cap_max}], "
                f"members={len(self.member_demand_ids)}, "
                f"id={self.demand_id[:8]})")


# ---------------------------------------------------------------------------
# Schedule result
# ---------------------------------------------------------------------------

@dataclass
class ScheduledNode:
    """One demand element placed at a specific time with specific resources."""
    demand: Demand
    start_time: float
    end_time: float
    assigned_resources: Dict[int, Resource]   # tier → resource

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    def __repr__(self):
        res_names = {t: r.name for t, r in self.assigned_resources.items()}
        return (f"ScheduledNode({self.demand.name!r}, "
                f"t=[{self.start_time:.2f},{self.end_time:.2f}], "
                f"resources={res_names})")


@dataclass
class ScheduleResult:
    """
    Final output of the solver pipeline.

    Attributes
    ----------
    scheduled_nodes : list[ScheduledNode]
        Every demand successfully placed.
    unscheduled_demands : list[Demand]
        Demands that could not be accommodated.
    kpi : float
        K(A, D) = Σ w_d(A) / Σ w_d(D).
    kpi_lp : float | None
        K_LP(A, D) relative to LP-relaxation upper bound (if computed).
    total_weight : float
        Σ w_d for scheduled demands.
    solver_name : str
        Which solver produced this result.
    metadata : dict
        Timing, iteration counts, etc.
    """
    scheduled_nodes: List[ScheduledNode]
    unscheduled_demands: List[Demand]
    total_weight: float
    kpi: float
    solver_name: str
    kpi_lp: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self):
        return (f"ScheduleResult(solver={self.solver_name!r}, "
                f"scheduled={len(self.scheduled_nodes)}, "
                f"unscheduled={len(self.unscheduled_demands)}, "
                f"KPI={self.kpi:.3f})")
