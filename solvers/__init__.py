"""
hyperscheduler.solvers
======================
Phase 3: Objective function + all MWIS solvers.

Solver registry
---------------
  "greedy"   → GreedySolver             (built-in, no extra deps)
  "lp"       → LPRelaxationSolver       (requires: pulp)
  "ilp"      → ILPSolver                (requires: pulp)
  "sa"       → SimulatedAnnealingSolver  (built-in, no extra deps)
  "cpsat"    → CpSatSolver              (requires: pip install ortools)
  "networkx" → NetworkXSolver           (requires: pip install networkx)
  "hexaly"   → HexalySolver             (requires: pip install hexaly + license)
"""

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

__all__ = [
    "ObjectiveFunction", "ObjectiveWeights",
    "MWISSolver",
    "GreedySolver",
    "LPRelaxationSolver",
    "ILPSolver",
    "SimulatedAnnealingSolver",
    "CpSatSolver",
    "NetworkXSolver",
    "HexalySolver",
]
