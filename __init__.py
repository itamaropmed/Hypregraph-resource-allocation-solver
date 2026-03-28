"""
hyperscheduler
==============
A hypergraph-based resource scheduling and allocation framework.

Three-phase pipeline
--------------------
1. Path Generation    — PathGenerator builds a bank of feasible allocation paths.
2. Conflict Hypergraph — HypergraphBuilder constructs H = (V_H, E_H).
3. MWIS Optimization  — Solvers select the max-weight independent set.

Solver options
--------------
  "greedy"   → GreedySolver             (built-in)
  "sa"       → SimulatedAnnealingSolver  (built-in)
  "lp"       → LPRelaxationSolver       (pip install pulp)
  "ilp"      → ILPSolver                (pip install pulp)
  "cpsat"    → CpSatSolver              (pip install ortools)   ← recommended
  "networkx" → NetworkXSolver           (pip install networkx)
  "hexaly"   → HexalySolver             (pip install hexaly + license)
"""

from hyperscheduler.core.models import (
    TimeWindow, Resource, Demand, GroupDemand, ScheduledNode, ScheduleResult,
)
from hyperscheduler.core.constraints import (
    Constraint, ConstraintGroup,
    NoDoubleBookingConstraint, WithinHorizonConstraint,
    ResourceAvailabilityConstraint, EarliestStartConstraint,
    DeadlineConstraint, EligibleResourceConstraint,
    AffinityConstraint, MinimumBufferConstraint,
    ShiftBoundaryConstraint, MaxDailyLoadConstraint, GroupCapacityConstraint,
)
from hyperscheduler.paths.generator import AllocationPath, PathGenerator
from hyperscheduler.hypergraph.builder import (
    ConflictType, HyperEdge, ConflictDetector,
    DemandOverlapDetector, ResourceOverlapDetector, GroupCapacityDetector,
    ConflictHypergraph, HypergraphBuilder,
)
from hyperscheduler.solvers.objective import ObjectiveFunction, ObjectiveWeights
from hyperscheduler.solvers.mwis import (
    MWISSolver,
    GreedySolver,
    LPRelaxationSolver,
    ILPSolver,
    SimulatedAnnealingSolver,
    CpSatSolver,
    NetworkXSolver,
    HexalySolver,
)
from hyperscheduler.bank_tuner.tuner import BankSizeTuner, TuningResult
from hyperscheduler.pipeline import SchedulingPipeline

__version__ = "0.2.0"

__all__ = [
    # Core
    "TimeWindow", "Resource", "Demand", "GroupDemand",
    "ScheduledNode", "ScheduleResult",
    # Constraints
    "Constraint", "ConstraintGroup",
    "NoDoubleBookingConstraint", "WithinHorizonConstraint",
    "ResourceAvailabilityConstraint", "EarliestStartConstraint",
    "DeadlineConstraint", "EligibleResourceConstraint",
    "AffinityConstraint", "MinimumBufferConstraint",
    "ShiftBoundaryConstraint", "MaxDailyLoadConstraint",
    "GroupCapacityConstraint",
    # Paths
    "AllocationPath", "PathGenerator",
    # Hypergraph
    "ConflictType", "HyperEdge",
    "ConflictDetector",
    "DemandOverlapDetector", "ResourceOverlapDetector", "GroupCapacityDetector",
    "ConflictHypergraph", "HypergraphBuilder",
    # Solvers
    "ObjectiveFunction", "ObjectiveWeights",
    "MWISSolver",
    "GreedySolver", "LPRelaxationSolver", "ILPSolver",
    "SimulatedAnnealingSolver",
    "CpSatSolver", "NetworkXSolver", "HexalySolver",
    # Tuner
    "BankSizeTuner", "TuningResult",
    # Pipeline
    "SchedulingPipeline",
]
