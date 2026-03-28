"""
hyperscheduler.pipeline
========================
Top-level orchestration: runs all three phases end-to-end.

    pipeline = SchedulingPipeline(
        resources_by_tier=...,
        demands=...,
        constraints=...,
        horizon=T,
    )
    result = pipeline.run(bank_size=200, solver="sa")

For bank size selection, use:
    tuning = pipeline.tune_bank_size(min_iterations=100)
    pipeline.bank_tuner.plot(tuning)
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Union

from hyperscheduler.core.models import Demand, Resource, ScheduleResult
from hyperscheduler.core.constraints import ConstraintGroup
from hyperscheduler.hypergraph.builder import HypergraphBuilder, ConflictHypergraph
from hyperscheduler.paths.generator import AllocationPath, PathGenerator
from hyperscheduler.solvers.mwis import (
    GreedySolver, ILPSolver, LPRelaxationSolver,
    MWISSolver, SimulatedAnnealingSolver,
    CpSatSolver, NetworkXSolver, HexalySolver,
)
from hyperscheduler.solvers.objective import ObjectiveFunction
from hyperscheduler.bank_tuner.tuner import BankSizeTuner, TuningResult


SOLVER_REGISTRY: Dict[str, type] = {
    "greedy":   GreedySolver,
    "lp":       LPRelaxationSolver,
    "ilp":      ILPSolver,
    "sa":       SimulatedAnnealingSolver,
    "cpsat":    CpSatSolver,       # Google OR-Tools  (pip install ortools)
    "networkx": NetworkXSolver,    # NetworkX         (pip install networkx)
    "hexaly":   HexalySolver,      # Hexaly Optimizer (pip install hexaly + license)
}


class SchedulingPipeline:
    """
    Full three-phase scheduling pipeline.

    Parameters
    ----------
    resources_by_tier : dict[int, list[Resource]]
        Partitioned resource pool R = ⋃ R_i.
    demands : list[Demand]
        All demands D (individual + group).
    constraints : ConstraintGroup
        Active constraint set C.
    horizon : float
        Scheduling horizon T.
    objective : ObjectiveFunction | None
        Defaults to pure demand-weight maximisation.
    time_step : float
        Granularity of start-time search in path generation.
    seed : int | None
        Global random seed.
    """

    def __init__(
        self,
        resources_by_tier: Dict[int, List[Resource]],
        demands: List[Demand],
        constraints: ConstraintGroup,
        horizon: float,
        objective: Optional[ObjectiveFunction] = None,
        time_step: float = 1.0,
        seed: Optional[int] = None,
    ):
        self.resources_by_tier = resources_by_tier
        self.demands = demands
        self.constraints = constraints
        self.horizon = horizon
        self.objective = objective or ObjectiveFunction.default()
        self.time_step = time_step
        self.seed = seed

        # Exposed for inspection after run()
        self.last_bank: Optional[List[AllocationPath]] = None
        self.last_hypergraph: Optional[ConflictHypergraph] = None
        self.last_result: Optional[ScheduleResult] = None

    # ------------------------------------------------------------------
    # Main run
    # ------------------------------------------------------------------

    def run(
        self,
        bank_size: int = 100,
        solver: Union[str, MWISSolver] = "greedy",
        bank_strategy: str = "mixed",
        verbose: bool = False,
        solver_kwargs: Optional[Dict[str, Any]] = None,
    ) -> ScheduleResult:
        """
        Execute the full pipeline.

        Parameters
        ----------
        bank_size : int
            Number of paths to generate in Phase 1.
        solver : str | MWISSolver
            Which solver to use in Phase 3.
            Strings: "greedy", "lp", "ilp", "sa".
        bank_strategy : str
            Path generation strategy: "greedy", "random", "mixed", "diverse".
        verbose : bool
            Print progress to stdout.
        solver_kwargs : dict | None
            Extra keyword arguments forwarded to the solver constructor.

        Returns
        -------
        ScheduleResult
        """
        wall_start = time.perf_counter()

        # ---- Phase 1: Path generation ----
        if verbose:
            print(f"[Pipeline] Phase 1 — generating bank (size={bank_size}) …")
        gen = PathGenerator(
            resources_by_tier=self.resources_by_tier,
            demands=self.demands,
            constraints=self.constraints,
            horizon=self.horizon,
            time_step=self.time_step,
            seed=self.seed,
        )
        bank = gen.generate_bank(
            bank_size=bank_size,
            strategy=bank_strategy,
            verbose=verbose,
        )
        self.last_bank = bank

        if verbose:
            print(f"[Pipeline] Phase 1 done — {len(bank)} paths generated.")

        # ---- Phase 2: Hypergraph construction ----
        if verbose:
            print("[Pipeline] Phase 2 — building conflict hypergraph …")
        builder = HypergraphBuilder()
        hg = builder.build(bank, verbose=verbose)
        self.last_hypergraph = hg

        if verbose:
            print(f"[Pipeline] Phase 2 done — {hg.summary()}")

        # ---- Phase 3: MWIS solving ----
        if verbose:
            print(f"[Pipeline] Phase 3 — solving MWIS (solver={solver!r}) …")

        solver_instance = self._resolve_solver(solver, solver_kwargs or {})
        result = solver_instance.solve(hg, self.objective, self.demands)
        self.last_result = result

        elapsed = time.perf_counter() - wall_start
        result.metadata["pipeline_time_s"] = round(elapsed, 4)

        if verbose:
            print(f"[Pipeline] Done in {elapsed:.2f}s — {result}")

        return result

    # ------------------------------------------------------------------
    # Multi-solver run (returns best)
    # ------------------------------------------------------------------

    def run_all_solvers(
        self,
        bank_size: int = 100,
        bank_strategy: str = "mixed",
        verbose: bool = False,
    ) -> Dict[str, ScheduleResult]:
        """
        Run all four solvers on the same bank and return results keyed
        by solver name.  Useful for benchmarking.
        """
        # Generate bank and hypergraph once
        gen = PathGenerator(
            resources_by_tier=self.resources_by_tier,
            demands=self.demands,
            constraints=self.constraints,
            horizon=self.horizon,
            time_step=self.time_step,
            seed=self.seed,
        )
        bank = gen.generate_bank(bank_size=bank_size, strategy=bank_strategy,
                                  verbose=verbose)
        self.last_bank = bank
        hg = HypergraphBuilder().build(bank, verbose=verbose)
        self.last_hypergraph = hg

        results: Dict[str, ScheduleResult] = {}
        solvers = {
            "greedy":   GreedySolver(),
            "sa":       SimulatedAnnealingSolver(),
        }
        # Add free solvers if available
        try:
            import ortools  # noqa: F401
            solvers["cpsat"] = CpSatSolver(time_limit_seconds=30.0)
        except ImportError:
            pass
        try:
            import networkx  # noqa: F401
            solvers["networkx"] = NetworkXSolver(strategy="ramsey")
        except ImportError:
            pass
        try:
            import pulp  # noqa: F401
            solvers["lp"]  = LPRelaxationSolver()
            solvers["ilp"] = ILPSolver(time_limit_seconds=30.0)
        except ImportError:
            pass
        # Hexaly only if explicitly requested (needs license)
        # solvers["hexaly"] = HexalySolver(time_limit_seconds=30.0)

        for name, s in solvers.items():
            try:
                r = s.solve(hg, self.objective, self.demands)
                results[name] = r
                if verbose:
                    print(f"  [{name}] KPI={r.kpi:.4f} "
                          f"weight={r.total_weight:.2f}")
            except Exception as e:
                if verbose:
                    print(f"  [{name}] FAILED: {e}")

        return results

    # ------------------------------------------------------------------
    # Bank size tuning
    # ------------------------------------------------------------------

    def tune_bank_size(
        self,
        min_iterations: int = 100,
        bank_sizes: Optional[List[int]] = None,
        verbose: bool = True,
    ) -> TuningResult:
        """
        Run the bank size convergence analysis.

        Returns a TuningResult.  Call pipeline.plot_tuning(result) to
        display the convergence curve.
        """
        tuner = BankSizeTuner(
            resources_by_tier=self.resources_by_tier,
            demands=self.demands,
            constraints=self.constraints,
            horizon=self.horizon,
            objective=self.objective,
            min_iterations=min_iterations,
            bank_sizes=bank_sizes,
            seed=self.seed,
            time_step=self.time_step,
        )
        self._last_tuner = tuner
        return tuner.run(verbose=verbose)

    def plot_tuning(self, result: TuningResult, save_path: Optional[str] = None):
        """Plot the tuning convergence curve."""
        tuner = BankSizeTuner(
            resources_by_tier=self.resources_by_tier,
            demands=self.demands,
            constraints=self.constraints,
            horizon=self.horizon,
        )
        return tuner.plot(result, save_path=save_path)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _resolve_solver(
        self, solver: Union[str, MWISSolver], kwargs: Dict[str, Any]
    ) -> MWISSolver:
        if isinstance(solver, MWISSolver):
            return solver
        key = solver.lower()
        if key not in SOLVER_REGISTRY:
            raise ValueError(
                f"Unknown solver {solver!r}. "
                f"Choose from {list(SOLVER_REGISTRY.keys())} "
                "or pass a MWISSolver instance."
            )
        return SOLVER_REGISTRY[key](**kwargs)

    def summary(self) -> Dict[str, Any]:
        """Return a human-readable summary of the last run."""
        if self.last_result is None:
            return {"status": "not_run"}
        r = self.last_result
        return {
            "scheduled": len(r.scheduled_nodes),
            "unscheduled": len(r.unscheduled_demands),
            "KPI": round(r.kpi, 4),
            "K_LP": round(r.kpi_lp, 4) if r.kpi_lp else None,
            "total_weight": round(r.total_weight, 3),
            "solver": r.solver_name,
            "bank_size": len(self.last_bank) if self.last_bank else None,
            "hypergraph_vertices": len(self.last_hypergraph.vertices) if self.last_hypergraph else None,
            "hypergraph_edges": len(self.last_hypergraph.edges) if self.last_hypergraph else None,
        }
