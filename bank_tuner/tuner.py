"""
hyperscheduler.bank_tuner.tuner
================================
Bank size selection helper.

Workflow:
  1.  Compute the LP relaxation upper bound W_LP* (theoretical ceiling).
  2.  Run the full pipeline for increasing bank sizes, using a swarm of
      greedy + SA "rescue" solvers at each size.
  3.  Record KPI and K_LP for every iteration (≥ 100 total).
  4.  Plot KPI vs bank size convergence curve so the user can choose.

The user then picks a bank size where the curve has converged
(i.e. marginal returns are negligible).
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from hyperscheduler.core.models import Demand, Resource, ScheduleResult
from hyperscheduler.core.constraints import ConstraintGroup
from hyperscheduler.hypergraph.builder import HypergraphBuilder
from hyperscheduler.paths.generator import PathGenerator
from hyperscheduler.solvers.mwis import (
    GreedySolver, LPRelaxationSolver, SimulatedAnnealingSolver,
)
from hyperscheduler.solvers.objective import ObjectiveFunction


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class TuningRecord:
    bank_size: int
    iteration: int
    solver_name: str
    kpi: float
    kpi_lp: Optional[float]
    total_weight: float
    solve_time_s: float


@dataclass
class TuningResult:
    records: List[TuningRecord]
    lp_upper_bound: float
    total_demand_weight: float
    best_bank_size: int
    best_kpi: float
    recommended_bank_size: int     # elbow of the convergence curve
    elapsed_seconds: float

    def summary(self) -> Dict[str, Any]:
        return {
            "lp_upper_bound": self.lp_upper_bound,
            "best_kpi": round(self.best_kpi, 4),
            "best_bank_size": self.best_bank_size,
            "recommended_bank_size": self.recommended_bank_size,
            "total_iterations": len(self.records),
            "elapsed_s": round(self.elapsed_seconds, 2),
        }


# ---------------------------------------------------------------------------
# Tuner
# ---------------------------------------------------------------------------

class BankSizeTuner:
    """
    Helps the user select an appropriate path bank size.

    Parameters
    ----------
    resources_by_tier : dict[int, list[Resource]]
    demands : list[Demand]
    constraints : ConstraintGroup
    horizon : float
    objective : ObjectiveFunction | None
        Default: maximise demand weight.
    min_iterations : int
        Minimum number of (bank_size, solver) evaluations (≥ 100).
    bank_sizes : list[int] | None
        Explicit list of sizes to sweep.  If None, sizes are generated
        automatically from a smart geometric schedule.
    seed : int | None
    time_step : float
    """

    def __init__(
        self,
        resources_by_tier: Dict[int, List[Resource]],
        demands: List[Demand],
        constraints: ConstraintGroup,
        horizon: float,
        objective: Optional[ObjectiveFunction] = None,
        min_iterations: int = 100,
        bank_sizes: Optional[List[int]] = None,
        seed: Optional[int] = None,
        time_step: float = 1.0,
    ):
        self.resources_by_tier = resources_by_tier
        self.demands = demands
        self.constraints = constraints
        self.horizon = horizon
        self.objective = objective or ObjectiveFunction.default()
        self.min_iterations = max(min_iterations, 100)
        self.bank_sizes = bank_sizes
        self.seed = seed
        self.time_step = time_step

        self._total_demand_weight = sum(d.priority for d in demands)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self, verbose: bool = True) -> TuningResult:
        """
        Run the convergence sweep.

        Returns a TuningResult with all records and the recommended
        bank size.  Call .plot() on the result to visualise.
        """
        wall_start = time.perf_counter()

        # Step 1: LP upper bound
        lp_bound = self._compute_lp_bound(verbose)

        # Step 2: Build bank size schedule
        sizes = self.bank_sizes or self._generate_sizes()

        # Ensure at least min_iterations evaluations by repeating/expanding
        swarm_size = max(1, math.ceil(self.min_iterations / len(sizes)))

        if verbose:
            print(f"\n[BankTuner] LP upper bound W_LP* = {lp_bound:.3f}")
            print(f"[BankTuner] Total demand weight   = {self._total_demand_weight:.3f}")
            print(f"[BankTuner] Sweeping {len(sizes)} bank sizes × "
                  f"{swarm_size} runs = {len(sizes)*swarm_size} iterations\n")

        records: List[TuningRecord] = []
        iteration = 0

        for size in sizes:
            for run_idx in range(swarm_size):
                iteration += 1
                seed_i = (self.seed or 0) + iteration

                # Generate path bank
                gen = PathGenerator(
                    resources_by_tier=self.resources_by_tier,
                    demands=self.demands,
                    constraints=self.constraints,
                    horizon=self.horizon,
                    time_step=self.time_step,
                    seed=seed_i,
                )
                bank = gen.generate_bank(bank_size=size, strategy="mixed")

                # Build hypergraph
                builder = HypergraphBuilder()
                hg = builder.build(bank)

                # Swarm: run Greedy + SA (rescue) and pick best
                results = []

                t0 = time.perf_counter()
                g_res = GreedySolver(seed=seed_i).solve(hg, self.objective, self.demands)
                results.append(g_res)

                # SA rescue on every other run
                if run_idx % 2 == 0:
                    sa_res = SimulatedAnnealingSolver(
                        max_iterations=500, restarts=2, seed=seed_i
                    ).solve(hg, self.objective, self.demands)
                    results.append(sa_res)

                best = max(results, key=lambda r: r.total_weight)
                solve_time = time.perf_counter() - t0

                kpi_lp = (best.total_weight / lp_bound
                           if lp_bound > 0 else None)

                rec = TuningRecord(
                    bank_size=size,
                    iteration=iteration,
                    solver_name=best.solver_name,
                    kpi=best.kpi,
                    kpi_lp=kpi_lp,
                    total_weight=best.total_weight,
                    solve_time_s=solve_time,
                )
                records.append(rec)

                if verbose and (iteration % 10 == 0 or iteration == 1):
                    lp_str = f"  K_LP={kpi_lp:.3f}" if kpi_lp else ""
                    print(f"  iter {iteration:4d} | bank={size:5d} | "
                          f"KPI={best.kpi:.4f}{lp_str} | "
                          f"solver={best.solver_name}")

        # Step 3: Find best + recommended (elbow)
        best_record = max(records, key=lambda r: r.kpi)
        recommended = self._find_elbow(records)

        elapsed = time.perf_counter() - wall_start

        result = TuningResult(
            records=records,
            lp_upper_bound=lp_bound,
            total_demand_weight=self._total_demand_weight,
            best_bank_size=best_record.bank_size,
            best_kpi=best_record.kpi,
            recommended_bank_size=recommended,
            elapsed_seconds=elapsed,
        )

        if verbose:
            print(f"\n[BankTuner] Done in {elapsed:.1f}s")
            print(f"[BankTuner] Best KPI={best_record.kpi:.4f} "
                  f"at bank_size={best_record.bank_size}")
            print(f"[BankTuner] Recommended bank_size={recommended} "
                  f"(elbow of convergence curve)")

        return result

    # ------------------------------------------------------------------
    # LP upper bound (tiny bank just to construct hypergraph)
    # ------------------------------------------------------------------

    def _compute_lp_bound(self, verbose: bool) -> float:
        if verbose:
            print("[BankTuner] Computing LP upper bound …")

        try:
            gen = PathGenerator(
                resources_by_tier=self.resources_by_tier,
                demands=self.demands,
                constraints=self.constraints,
                horizon=self.horizon,
                time_step=self.time_step,
                seed=self.seed,
            )
            bank = gen.generate_bank(bank_size=50, strategy="greedy")
            hg = HypergraphBuilder().build(bank)
            lp_res = LPRelaxationSolver().solve(hg, self.objective, self.demands)
            # W_LP* is stored in metadata as lp_upper_bound via SolverResult;
            # we retrieve it from the KPI ratio
            if lp_res.kpi > 0 and self._total_demand_weight > 0:
                # kpi = total_w / total_demand_w  →  total_w = kpi * total_demand_w
                # But we want W_LP* from the LP objective, not the rounded solution.
                # Extract from metadata if present.
                raw_lp = lp_res.metadata.get("lp_upper_bound_raw")
                if raw_lp:
                    return float(raw_lp)
            return self._total_demand_weight   # conservative fallback
        except Exception:
            return self._total_demand_weight

    # ------------------------------------------------------------------
    # Size schedule generation (geometric with denser early sampling)
    # ------------------------------------------------------------------

    def _generate_sizes(self) -> List[int]:
        """
        Geometric sequence: starts small, grows to a large cap.
        Denser at low sizes (where gains are largest).
        """
        n_resources = sum(len(v) for v in self.resources_by_tier.values())
        n_demands = len(self.demands)
        base = max(5, n_resources)
        cap = max(base * 20, n_demands * 3)

        sizes = []
        s = base
        while s <= cap:
            sizes.append(int(s))
            # Geometric growth: faster at start, slower near cap
            if s < cap / 4:
                s *= 1.5
            elif s < cap / 2:
                s *= 1.3
            else:
                s *= 1.15

        sizes = sorted(set(sizes))
        # Pad to ensure min_iterations is reachable
        if len(sizes) < 10:
            step = max(1, (cap - base) // 10)
            sizes = list(range(base, int(cap) + 1, step))

        return sizes

    # ------------------------------------------------------------------
    # Elbow detection
    # ------------------------------------------------------------------

    def _find_elbow(self, records: List[TuningRecord]) -> int:
        """
        Find the 'elbow' of the KPI-vs-bank_size curve:
        the smallest bank size where marginal KPI gain drops below
        a threshold (1% of max gain).
        """
        from collections import defaultdict

        # Average KPI per bank size
        size_kpis: Dict[int, List[float]] = defaultdict(list)
        for r in records:
            size_kpis[r.bank_size].append(r.kpi)

        sorted_sizes = sorted(size_kpis.keys())
        avg_kpis = [sum(size_kpis[s]) / len(size_kpis[s]) for s in sorted_sizes]

        if len(avg_kpis) < 3:
            return sorted_sizes[-1]

        max_kpi = max(avg_kpis)
        min_kpi = min(avg_kpis)
        threshold = 0.01 * (max_kpi - min_kpi)

        for i in range(1, len(sorted_sizes)):
            gain = avg_kpis[i] - avg_kpis[i - 1]
            if gain < threshold:
                return sorted_sizes[i]

        return sorted_sizes[-1]

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot(self, result: TuningResult, save_path: Optional[str] = None):
        """
        Plot KPI and K_LP convergence curves vs bank size.
        Marks the recommended bank size with a vertical dashed line.

        Requires: matplotlib
        """
        try:
            import matplotlib.pyplot as plt
            import numpy as np
        except ImportError:
            raise ImportError("matplotlib is required for plotting. "
                              "Install with: pip install matplotlib")

        from collections import defaultdict

        size_kpis: Dict[int, List[float]] = defaultdict(list)
        size_klps: Dict[int, List[float]] = defaultdict(list)

        for r in result.records:
            size_kpis[r.bank_size].append(r.kpi)
            if r.kpi_lp is not None:
                size_klps[r.bank_size].append(r.kpi_lp)

        sizes = sorted(size_kpis.keys())
        mean_kpi = [np.mean(size_kpis[s]) for s in sizes]
        std_kpi  = [np.std(size_kpis[s])  for s in sizes]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Bank Size Convergence Analysis", fontsize=14, fontweight="bold")

        # --- Left: KPI vs bank size ---
        ax = axes[0]
        ax.plot(sizes, mean_kpi, "b-o", label="Mean KPI K(A,D)", linewidth=2,
                markersize=5)
        ax.fill_between(
            sizes,
            [m - s for m, s in zip(mean_kpi, std_kpi)],
            [m + s for m, s in zip(mean_kpi, std_kpi)],
            alpha=0.2, color="blue", label="±1 std",
        )
        if size_klps:
            mean_klp = [np.mean(size_klps[s]) if s in size_klps else None
                        for s in sizes]
            ax.plot(sizes, mean_klp, "g--s", label="Mean K_LP", linewidth=1.5,
                    markersize=4)

        ax.axvline(result.recommended_bank_size, color="red", linestyle=":",
                   linewidth=2, label=f"Recommended ({result.recommended_bank_size})")
        ax.axhline(result.best_kpi, color="gray", linestyle="--", alpha=0.5,
                   label=f"Best KPI={result.best_kpi:.3f}")
        ax.set_xlabel("Bank Size", fontsize=11)
        ax.set_ylabel("KPI", fontsize=11)
        ax.set_title("KPI Convergence vs Bank Size")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)

        # --- Right: KPI scatter per iteration ---
        ax2 = axes[1]
        iters = [r.iteration for r in result.records]
        kpis  = [r.kpi for r in result.records]
        cols  = [r.bank_size for r in result.records]
        sc = ax2.scatter(iters, kpis, c=cols, cmap="viridis", alpha=0.7, s=20)
        plt.colorbar(sc, ax=ax2, label="Bank Size")
        ax2.set_xlabel("Iteration", fontsize=11)
        ax2.set_ylabel("KPI", fontsize=11)
        ax2.set_title("KPI per Iteration (coloured by bank size)")
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1.05)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[BankTuner] Plot saved to {save_path}")

        plt.show()
        return fig
