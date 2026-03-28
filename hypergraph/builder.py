"""
hyperscheduler.hypergraph.builder
==================================
Phase 2: Construct the conflict hypergraph H = (V_H, E_H).

Vertices  → AllocationPath objects from the bank.
Hyperedges → subsets of mutually exclusive paths.

Conflict types (extensible via ConflictDetector subclasses):
  - DEMAND_OVERLAP   : two paths claim the same demand element
  - RESOURCE_OVERLAP : two paths use the same exclusive resource at overlapping times
  - GROUP_CAPACITY   : group paths that collectively violate cap_min/cap_max
"""

from __future__ import annotations

import itertools
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from hyperscheduler.core.models import TimeWindow
from hyperscheduler.paths.generator import AllocationPath


# ---------------------------------------------------------------------------
# Conflict types
# ---------------------------------------------------------------------------

class ConflictType(str, Enum):
    DEMAND_OVERLAP   = "demand_overlap"
    RESOURCE_OVERLAP = "resource_overlap"
    GROUP_CAPACITY   = "group_capacity"
    CUSTOM           = "custom"


@dataclass(frozen=True)
class HyperEdge:
    """
    An immutable hyperedge: a frozenset of mutually exclusive path IDs.

    Attributes
    ----------
    path_ids : frozenset[str]
        IDs of all paths in the conflict group.
    conflict_type : ConflictType
        What caused this conflict.
    metadata : dict
        Optional extra info (e.g. which resource caused a resource conflict).
    """
    path_ids: FrozenSet[str]
    conflict_type: ConflictType
    metadata: Dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    def __len__(self):
        return len(self.path_ids)

    def __repr__(self):
        return (f"HyperEdge(type={self.conflict_type.value}, "
                f"size={len(self.path_ids)}, "
                f"paths={[p[:6] for p in sorted(self.path_ids)]})")


# ---------------------------------------------------------------------------
# Conflict detectors (strategy pattern — fully extensible)
# ---------------------------------------------------------------------------

class ConflictDetector(ABC):
    """Base class for conflict detection strategies."""

    conflict_type: ConflictType = ConflictType.CUSTOM

    @abstractmethod
    def detect(
        self,
        paths: List[AllocationPath],
    ) -> List[HyperEdge]:
        """Return all hyperedges produced by this detector."""


class DemandOverlapDetector(ConflictDetector):
    """
    Detect pairs of paths that claim the same individual demand element.
    Each conflicting pair → one binary hyperedge.
    Larger cliques are implied by transitivity in the MWIS formulation.
    """
    conflict_type = ConflictType.DEMAND_OVERLAP

    def detect(self, paths: List[AllocationPath]) -> List[HyperEdge]:
        # Group paths by the demand IDs they cover
        demand_to_paths: Dict[str, List[str]] = {}
        for path in paths:
            for did in path.demand_ids:
                demand_to_paths.setdefault(did, []).append(path.path_id)

        edges: List[HyperEdge] = []
        seen: Set[FrozenSet[str]] = set()

        for did, path_ids in demand_to_paths.items():
            if len(path_ids) < 2:
                continue
            # All pairs that share this demand
            for p1, p2 in itertools.combinations(path_ids, 2):
                key = frozenset([p1, p2])
                if key not in seen:
                    seen.add(key)
                    edges.append(HyperEdge(
                        path_ids=key,
                        conflict_type=ConflictType.DEMAND_OVERLAP,
                        metadata={"demand_id": did},
                    ))
        return edges


class ResourceOverlapDetector(ConflictDetector):
    """
    Detect pairs of paths that use the same exclusive resource (capacity=1)
    during overlapping time windows.
    """
    conflict_type = ConflictType.RESOURCE_OVERLAP

    def detect(self, paths: List[AllocationPath]) -> List[HyperEdge]:
        edges: List[HyperEdge] = []
        seen: Set[FrozenSet[str]] = set()

        for i, p1 in enumerate(paths):
            for j, p2 in enumerate(paths):
                if j <= i:
                    continue
                key = frozenset([p1.path_id, p2.path_id])
                if key in seen:
                    continue

                conflict_resource = self._find_resource_conflict(p1, p2)
                if conflict_resource is not None:
                    seen.add(key)
                    edges.append(HyperEdge(
                        path_ids=key,
                        conflict_type=ConflictType.RESOURCE_OVERLAP,
                        metadata={"resource_id": conflict_resource},
                    ))
        return edges

    def _find_resource_conflict(
        self,
        p1: AllocationPath,
        p2: AllocationPath,
    ) -> Optional[str]:
        """Return resource_id of first conflicting resource, or None."""
        for r1, tw1 in p1.resource_usage:
            if r1.capacity > 1:
                continue   # shared resource — no conflict
            for r2, tw2 in p2.resource_usage:
                if r2.capacity > 1:
                    continue
                if r1 == r2 and tw1.overlaps(tw2):
                    return r1.resource_id
        return None


class GroupCapacityDetector(ConflictDetector):
    """
    For group demand paths: detect combinations where the same group slot
    is served by multiple group paths simultaneously (impossible — only
    one group path per group demand can be selected).
    Also detects group paths that would over-subscribe a member patient
    (a patient in two group paths at the same time).
    """
    conflict_type = ConflictType.GROUP_CAPACITY

    def detect(self, paths: List[AllocationPath]) -> List[HyperEdge]:
        group_paths = [p for p in paths if p.path_type == "group"]
        edges: List[HyperEdge] = []
        seen: Set[FrozenSet[str]] = set()

        # Rule 1: Two group paths for the same group demand → mutually exclusive
        from collections import defaultdict
        by_group: Dict[str, List[str]] = defaultdict(list)
        for p in group_paths:
            if p.group_demand is not None:
                by_group[p.group_demand.demand_id].append(p.path_id)

        for gid, pids in by_group.items():
            if len(pids) < 2:
                continue
            for p1, p2 in itertools.combinations(pids, 2):
                key = frozenset([p1, p2])
                if key not in seen:
                    seen.add(key)
                    edges.append(HyperEdge(
                        path_ids=key,
                        conflict_type=ConflictType.GROUP_CAPACITY,
                        metadata={"group_demand_id": gid,
                                  "reason": "same_group_two_paths"},
                    ))

        # Rule 2: A member patient cannot appear in two group paths
        #         that overlap in time
        member_path_map: Dict[str, List[AllocationPath]] = defaultdict(list)
        for p in group_paths:
            for did in p.demand_ids:
                if p.group_demand and did != p.group_demand.demand_id:
                    member_path_map[did].append(p)

        for mid, mpaths in member_path_map.items():
            if len(mpaths) < 2:
                continue
            for p1, p2 in itertools.combinations(mpaths, 2):
                # Check temporal overlap of the group slots
                tw1 = TimeWindow(p1.nodes[0].start_time, p1.nodes[0].end_time)
                tw2 = TimeWindow(p2.nodes[0].start_time, p2.nodes[0].end_time)
                if tw1.overlaps(tw2):
                    key = frozenset([p1.path_id, p2.path_id])
                    if key not in seen:
                        seen.add(key)
                        edges.append(HyperEdge(
                            path_ids=key,
                            conflict_type=ConflictType.GROUP_CAPACITY,
                            metadata={"member_demand_id": mid,
                                      "reason": "member_double_booked"},
                        ))
        return edges


# ---------------------------------------------------------------------------
# Hypergraph
# ---------------------------------------------------------------------------

@dataclass
class ConflictHypergraph:
    """
    H = (V_H, E_H)

    V_H → dict[path_id, AllocationPath]
    E_H → list[HyperEdge]
    """
    vertices: Dict[str, AllocationPath]    # path_id → path
    edges: List[HyperEdge]
    build_time_seconds: float = 0.0

    # ------------------------------------------------------------------
    # Adjacency helpers for solvers
    # ------------------------------------------------------------------

    def conflicts_of(self, path_id: str) -> Set[str]:
        """Return all path IDs that conflict with *path_id*."""
        result: Set[str] = set()
        for edge in self.edges:
            if path_id in edge.path_ids:
                result.update(edge.path_ids - {path_id})
        return result

    def are_conflicting(self, pid1: str, pid2: str) -> bool:
        key = frozenset([pid1, pid2])
        return any(key.issubset(e.path_ids) for e in self.edges)

    def is_independent_set(self, path_ids: Set[str]) -> bool:
        """Return True iff *path_ids* form a valid independent set."""
        for edge in self.edges:
            if len(edge.path_ids & path_ids) > 1:
                return False
        return True

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def summary(self) -> Dict[str, Any]:
        type_counts: Dict[str, int] = {}
        for e in self.edges:
            k = e.conflict_type.value
            type_counts[k] = type_counts.get(k, 0) + 1
        return {
            "n_vertices": len(self.vertices),
            "n_edges": len(self.edges),
            "conflict_types": type_counts,
            "build_time_s": round(self.build_time_seconds, 4),
        }

    def __repr__(self):
        return (f"ConflictHypergraph(|V|={len(self.vertices)}, "
                f"|E|={len(self.edges)})")


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

class HypergraphBuilder:
    """
    Constructs the conflict hypergraph from a bank of paths.

    Parameters
    ----------
    detectors : list[ConflictDetector] | None
        Conflict detectors to apply.  Default: all built-in detectors.
    """

    def __init__(
        self,
        detectors: Optional[List[ConflictDetector]] = None,
    ):
        if detectors is None:
            self.detectors: List[ConflictDetector] = [
                DemandOverlapDetector(),
                ResourceOverlapDetector(),
                GroupCapacityDetector(),
            ]
        else:
            self.detectors = detectors

    def add_detector(self, detector: ConflictDetector) -> "HypergraphBuilder":
        self.detectors.append(detector)
        return self

    def build(
        self,
        paths: List[AllocationPath],
        verbose: bool = False,
    ) -> ConflictHypergraph:
        """
        Build H = (V_H, E_H) from a path bank.
        """
        t0 = time.perf_counter()

        vertices = {p.path_id: p for p in paths}
        all_edges: List[HyperEdge] = []
        seen_keys: Set[FrozenSet[str]] = set()

        for detector in self.detectors:
            edges = detector.detect(paths)
            for e in edges:
                if e.path_ids not in seen_keys:
                    seen_keys.add(e.path_ids)
                    all_edges.append(e)
            if verbose:
                print(f"  [HypergraphBuilder] {detector.__class__.__name__}: "
                      f"{len(edges)} edges")

        elapsed = time.perf_counter() - t0
        hg = ConflictHypergraph(
            vertices=vertices,
            edges=all_edges,
            build_time_seconds=elapsed,
        )
        if verbose:
            print(f"  [HypergraphBuilder] Built: {hg.summary()}")
        return hg
