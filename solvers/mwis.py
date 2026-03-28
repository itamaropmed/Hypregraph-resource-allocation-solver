"""
hyperscheduler.solvers.mwis
============================
Phase 3: Maximum Weight Independent Set (MWIS) solvers over H = (V_H, E_H).

Available solvers
-----------------
GreedySolver          — fast, deterministic baseline
LPRelaxationSolver    — LP relaxation → theoretical upper bound W_LP*
ILPSolver             — exact Branch-and-Bound via PuLP (slow for large H)
SimulatedAnnealingSolver — metaheuristic, best for large instances

All solvers share the same interface:
    solver.solve(hypergraph, objective, demands, horizon) → SolverResult
"""

from __future__ import annotations

import math
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from hyperscheduler.core.models import Demand, ScheduleResult, ScheduledNode
from hyperscheduler.hypergraph.builder import ConflictHypergraph
from hyperscheduler.paths.generator import AllocationPath
from hyperscheduler.solvers.objective import ObjectiveFunction


# ---------------------------------------------------------------------------
# Shared result helper
# ---------------------------------------------------------------------------

@dataclass
class SolverResult:
    """Raw output before conversion to ScheduleResult."""
    selected_paths: List[AllocationPath]
    lp_upper_bound: Optional[float]
    solve_time_seconds: float
    solver_name: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def _build_schedule_result(
    result: SolverResult,
    all_demands: List[Demand],
    objective: ObjectiveFunction,
) -> ScheduleResult:
    """Convert SolverResult → ScheduleResult with KPI computation."""
    scheduled_nodes: List[ScheduledNode] = []
    scheduled_demand_ids: Set[str] = set()

    for path in result.selected_paths:
        for node in path.nodes:
            if node.demand.demand_id not in scheduled_demand_ids:
                scheduled_nodes.append(node)
                scheduled_demand_ids.add(node.demand.demand_id)

    unscheduled = [d for d in all_demands
                   if d.demand_id not in scheduled_demand_ids]

    total_w = sum(n.demand.priority for n in scheduled_nodes)
    total_demand_w = sum(d.priority for d in all_demands)
    kpi = total_w / total_demand_w if total_demand_w > 0 else 0.0
    kpi_lp = (total_w / result.lp_upper_bound
               if result.lp_upper_bound and result.lp_upper_bound > 0
               else None)

    return ScheduleResult(
        scheduled_nodes=scheduled_nodes,
        unscheduled_demands=unscheduled,
        total_weight=total_w,
        kpi=kpi,
        kpi_lp=kpi_lp,
        solver_name=result.solver_name,
        metadata={**result.metadata, "solve_time_s": result.solve_time_seconds},
    )


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class MWISSolver(ABC):
    """Abstract base for MWIS solvers."""

    name: str = "AbstractSolver"

    @abstractmethod
    def solve(
        self,
        hypergraph: ConflictHypergraph,
        objective: ObjectiveFunction,
        all_demands: List[Demand],
    ) -> ScheduleResult:
        """Select an independent set of paths maximising the objective."""

    def _score_path(
        self, path: AllocationPath, objective: ObjectiveFunction
    ) -> float:
        return objective(path)


# ---------------------------------------------------------------------------
# 1. Greedy solver
# ---------------------------------------------------------------------------

class GreedySolver(MWISSolver):
    """
    Fast greedy MWIS: sort paths by score descending, greedily add
    each path if it does not conflict with already-selected paths.

    Parameters
    ----------
    shuffle_ties : bool
        Break ties randomly to allow multiple greedy runs.
    """
    name = "GreedySolver"

    def __init__(self, shuffle_ties: bool = True, seed: Optional[int] = None):
        self.shuffle_ties = shuffle_ties
        if seed is not None:
            random.seed(seed)

    def solve(
        self,
        hypergraph: ConflictHypergraph,
        objective: ObjectiveFunction,
        all_demands: List[Demand],
    ) -> ScheduleResult:
        t0 = time.perf_counter()
        paths = list(hypergraph.vertices.values())

        # Score and sort
        scored = [(objective(p), p) for p in paths]
        if self.shuffle_ties:
            random.shuffle(scored)
        scored.sort(key=lambda x: x[0], reverse=True)

        selected_ids: Set[str] = set()
        selected_paths: List[AllocationPath] = []
        blocked_ids: Set[str] = set()

        for score, path in scored:
            if path.path_id in blocked_ids:
                continue
            selected_ids.add(path.path_id)
            selected_paths.append(path)
            # Block all conflicting paths
            blocked_ids.update(hypergraph.conflicts_of(path.path_id))

        elapsed = time.perf_counter() - t0
        result = SolverResult(
            selected_paths=selected_paths,
            lp_upper_bound=None,
            solve_time_seconds=elapsed,
            solver_name=self.name,
        )
        return _build_schedule_result(result, all_demands, objective)


# ---------------------------------------------------------------------------
# 2. LP relaxation solver (upper bound)
# ---------------------------------------------------------------------------

class LPRelaxationSolver(MWISSolver):
    """
    LP relaxation of the MWIS ILP.

    Relaxes x_π ∈ {0,1} to x_π ∈ [0,1].
    Returns W_LP* as the theoretical upper bound and a rounded
    heuristic solution.

    Requires: PuLP  (pip install pulp)
    """
    name = "LPRelaxationSolver"

    def solve(
        self,
        hypergraph: ConflictHypergraph,
        objective: ObjectiveFunction,
        all_demands: List[Demand],
    ) -> ScheduleResult:
        try:
            import pulp
        except ImportError:
            raise ImportError("PuLP is required for LPRelaxationSolver. "
                              "Install with: pip install pulp")

        t0 = time.perf_counter()
        paths = list(hypergraph.vertices.values())
        path_ids = [p.path_id for p in paths]
        scores = {p.path_id: objective(p) for p in paths}

        prob = pulp.LpProblem("MWIS_LP_Relaxation", pulp.LpMaximize)
        x = {pid: pulp.LpVariable(f"x_{i}", lowBound=0, upBound=1)
             for i, pid in enumerate(path_ids)}

        # Objective
        prob += pulp.lpSum(scores[pid] * x[pid] for pid in path_ids)

        # Hyperedge constraints: Σ x_π ≤ 1 for each edge
        for i, edge in enumerate(hypergraph.edges):
            prob += (
                pulp.lpSum(x[pid] for pid in edge.path_ids if pid in x) <= 1,
                f"edge_{i}"
            )

        prob.solve(pulp.PULP_CBC_CMD(msg=0))

        lp_bound = pulp.value(prob.objective) or 0.0

        # Round to integer solution (heuristic)
        selected_paths: List[AllocationPath] = []
        selected_ids: Set[str] = set()
        blocked: Set[str] = set()

        # Sort by LP value descending then greedily round
        sorted_pids = sorted(path_ids,
                              key=lambda pid: pulp.value(x[pid]) or 0.0,
                              reverse=True)
        for pid in sorted_pids:
            if pid in blocked:
                continue
            val = pulp.value(x[pid]) or 0.0
            if val > 0.5:   # round up
                selected_ids.add(pid)
                selected_paths.append(hypergraph.vertices[pid])
                blocked.update(hypergraph.conflicts_of(pid))

        elapsed = time.perf_counter() - t0
        result = SolverResult(
            selected_paths=selected_paths,
            lp_upper_bound=lp_bound,
            solve_time_seconds=elapsed,
            solver_name=self.name,
            metadata={"lp_status": pulp.LpStatus[prob.status]},
        )
        return _build_schedule_result(result, all_demands, objective)


# ---------------------------------------------------------------------------
# 3. ILP solver (exact)
# ---------------------------------------------------------------------------

class ILPSolver(MWISSolver):
    """
    Exact ILP formulation of MWIS via PuLP.

    Solves the problem defined in the paper:
        max  Σ W_π x_π
        s.t. Σ_{π ∈ e} x_π ≤ 1   ∀ e ∈ E_H
             x_π ∈ {0, 1}

    Parameters
    ----------
    time_limit_seconds : float | None
        Stop after this many seconds (returns best-found solution).
    mip_gap : float
        Acceptable optimality gap (0.0 = exact).
    """
    name = "ILPSolver"

    def __init__(
        self,
        time_limit_seconds: Optional[float] = 60.0,
        mip_gap: float = 0.0,
    ):
        self.time_limit = time_limit_seconds
        self.mip_gap = mip_gap

    def solve(
        self,
        hypergraph: ConflictHypergraph,
        objective: ObjectiveFunction,
        all_demands: List[Demand],
    ) -> ScheduleResult:
        try:
            import pulp
        except ImportError:
            raise ImportError("PuLP is required for ILPSolver. "
                              "Install with: pip install pulp")

        t0 = time.perf_counter()
        paths = list(hypergraph.vertices.values())
        path_ids = [p.path_id for p in paths]
        scores = {p.path_id: objective(p) for p in paths}

        prob = pulp.LpProblem("MWIS_ILP", pulp.LpMaximize)
        x = {pid: pulp.LpVariable(f"x_{i}", cat="Binary")
             for i, pid in enumerate(path_ids)}

        prob += pulp.lpSum(scores[pid] * x[pid] for pid in path_ids)

        for i, edge in enumerate(hypergraph.edges):
            prob += (
                pulp.lpSum(x[pid] for pid in edge.path_ids if pid in x) <= 1,
                f"edge_{i}"
            )

        solver_opts: Dict[str, Any] = {"msg": 0}
        if self.time_limit is not None:
            solver_opts["timeLimit"] = self.time_limit
        if self.mip_gap > 0:
            solver_opts["gapRel"] = self.mip_gap

        prob.solve(pulp.PULP_CBC_CMD(**solver_opts))

        selected_paths = [
            hypergraph.vertices[pid]
            for pid in path_ids
            if (pulp.value(x[pid]) or 0.0) > 0.5
        ]

        elapsed = time.perf_counter() - t0
        result = SolverResult(
            selected_paths=selected_paths,
            lp_upper_bound=None,
            solve_time_seconds=elapsed,
            solver_name=self.name,
            metadata={
                "ilp_status": pulp.LpStatus[prob.status],
                "objective_value": pulp.value(prob.objective),
            },
        )
        return _build_schedule_result(result, all_demands, objective)


# ---------------------------------------------------------------------------
# 4. Simulated Annealing solver
# ---------------------------------------------------------------------------

class SimulatedAnnealingSolver(MWISSolver):
    """
    Metaheuristic MWIS solver using Simulated Annealing.

    Suitable for large hypergraphs where ILP is too slow.
    Starts from the greedy solution and explores the neighbourhood
    via add/remove/swap moves.

    Parameters
    ----------
    initial_temperature : float
        Starting temperature T_0.
    cooling_rate : float
        Geometric cooling α: T_{k+1} = α · T_k.
    max_iterations : int
        Total number of SA steps.
    restarts : int
        Number of random restarts (best solution is kept).
    seed : int | None
        For reproducibility.
    """
    name = "SimulatedAnnealingSolver"

    def __init__(
        self,
        initial_temperature: float = 10.0,
        cooling_rate: float = 0.995,
        max_iterations: int = 5000,
        restarts: int = 3,
        seed: Optional[int] = None,
    ):
        self.T0 = initial_temperature
        self.alpha = cooling_rate
        self.max_iter = max_iterations
        self.restarts = restarts
        if seed is not None:
            random.seed(seed)

    def solve(
        self,
        hypergraph: ConflictHypergraph,
        objective: ObjectiveFunction,
        all_demands: List[Demand],
    ) -> ScheduleResult:
        t0 = time.perf_counter()
        paths = list(hypergraph.vertices.values())

        best_paths: List[AllocationPath] = []
        best_score = -math.inf

        # Precompute conflict adjacency for fast lookup
        conflict_map: Dict[str, Set[str]] = {
            p.path_id: hypergraph.conflicts_of(p.path_id)
            for p in paths
        }
        scores = {p.path_id: objective(p) for p in paths}

        for restart in range(self.restarts):
            # Initialise with greedy solution
            current_ids = self._greedy_init(paths, conflict_map, scores)
            current_score = sum(scores[pid] for pid in current_ids)

            local_best_ids = set(current_ids)
            local_best_score = current_score
            T = self.T0

            for iteration in range(self.max_iter):
                move_type = random.choice(["add", "remove", "swap"])
                candidate_ids, delta = self._make_move(
                    current_ids, paths, conflict_map, scores, move_type
                )
                if candidate_ids is None:
                    continue

                # Metropolis acceptance
                if delta > 0 or random.random() < math.exp(delta / max(T, 1e-10)):
                    current_ids = candidate_ids
                    current_score += delta
                    if current_score > local_best_score:
                        local_best_score = current_score
                        local_best_ids = set(current_ids)

                T *= self.alpha

            if local_best_score > best_score:
                best_score = local_best_score
                best_paths = [hypergraph.vertices[pid] for pid in local_best_ids]

        elapsed = time.perf_counter() - t0
        result = SolverResult(
            selected_paths=best_paths,
            lp_upper_bound=None,
            solve_time_seconds=elapsed,
            solver_name=self.name,
            metadata={
                "restarts": self.restarts,
                "max_iter": self.max_iter,
                "best_score": best_score,
            },
        )
        return _build_schedule_result(result, all_demands, objective)

    # ------------------------------------------------------------------
    # SA helpers
    # ------------------------------------------------------------------

    def _greedy_init(
        self,
        paths: List[AllocationPath],
        conflict_map: Dict[str, Set[str]],
        scores: Dict[str, float],
    ) -> Set[str]:
        shuffled = list(paths)
        random.shuffle(shuffled)
        shuffled.sort(key=lambda p: scores[p.path_id], reverse=True)
        selected: Set[str] = set()
        blocked: Set[str] = set()
        for p in shuffled:
            if p.path_id not in blocked:
                selected.add(p.path_id)
                blocked.update(conflict_map[p.path_id])
        return selected

    def _make_move(
        self,
        current: Set[str],
        paths: List[AllocationPath],
        conflict_map: Dict[str, Set[str]],
        scores: Dict[str, float],
        move_type: str,
    ):
        all_ids = {p.path_id for p in paths}
        available = all_ids - current

        if move_type == "remove" and current:
            pid = random.choice(list(current))
            new = current - {pid}
            delta = -scores[pid]
            return new, delta

        if move_type == "add" and available:
            # Only paths not conflicting with any current selection
            feasible = [pid for pid in available
                        if not conflict_map[pid] & current]
            if not feasible:
                return None, 0
            pid = random.choice(feasible)
            new = current | {pid}
            delta = scores[pid]
            return new, delta

        if move_type == "swap" and current and available:
            remove_pid = random.choice(list(current))
            new_without = current - {remove_pid}
            # Feasible additions after removing remove_pid
            freed = conflict_map[remove_pid]
            feasible = [pid for pid in available
                        if pid != remove_pid
                        and not (conflict_map[pid] & new_without)]
            if not feasible:
                return None, 0
            add_pid = random.choice(feasible)
            new = new_without | {add_pid}
            delta = scores[add_pid] - scores[remove_pid]
            return new, delta

        return None, 0


# ---------------------------------------------------------------------------
# 5. Google OR-Tools CP-SAT solver
# ---------------------------------------------------------------------------

class CpSatSolver(MWISSolver):
    """
    MWIS solver using Google OR-Tools CP-SAT.

    CP-SAT is a modern constraint-programming / SAT-based solver that
    internally runs a portfolio of sub-solvers in parallel (LNS, LP
    relaxations, SAT propagation). It is **free**, pip-installable, and
    significantly faster than PuLP/CBC for set-packing problems.

    Install: pip install ortools

    Parameters
    ----------
    time_limit_seconds : float | None
        Wall-clock time limit.  None = solve to proven optimality.
    n_workers : int | None
        Number of parallel workers.  None = use all available cores.
    mip_gap : float
        Stop when relative gap ≤ this value (0.0 = exact).
    hint_from_greedy : bool
        Warm-start CP-SAT with the greedy solution as an initial hint.
        Almost always speeds up convergence.
    """
    name = "CpSatSolver"

    def __init__(
        self,
        time_limit_seconds: Optional[float] = 60.0,
        n_workers: Optional[int] = None,
        mip_gap: float = 0.0,
        hint_from_greedy: bool = True,
    ):
        self.time_limit = time_limit_seconds
        self.n_workers = n_workers
        self.mip_gap = mip_gap
        self.hint_from_greedy = hint_from_greedy

    def solve(
        self,
        hypergraph: ConflictHypergraph,
        objective: ObjectiveFunction,
        all_demands: List[Demand],
    ) -> ScheduleResult:
        try:
            from ortools.sat.python import cp_model
        except ImportError:
            raise ImportError(
                "Google OR-Tools is required for CpSatSolver.\n"
                "Install with: pip install ortools"
            )

        t0 = time.perf_counter()
        paths = list(hypergraph.vertices.values())
        path_ids = [p.path_id for p in paths]
        pid_to_idx = {pid: i for i, pid in enumerate(path_ids)}

        # Scale scores to integers (CP-SAT requires integer coefficients)
        raw_scores = {p.path_id: objective(p) for p in paths}
        scale = 10_000
        int_scores = {pid: max(1, int(s * scale)) for pid, s in raw_scores.items()}

        model = cp_model.CpModel()

        # Binary decision variables x[i] ∈ {0, 1}
        x = [model.new_bool_var(f"x_{i}") for i in range(len(paths))]

        # Hyperedge constraints: Σ x_π ≤ 1 for each hyperedge
        for edge in hypergraph.edges:
            edge_vars = [x[pid_to_idx[pid]]
                         for pid in edge.path_ids
                         if pid in pid_to_idx]
            if len(edge_vars) >= 2:
                model.add(sum(edge_vars) <= 1)

        # Objective: maximise Σ score_i * x_i
        model.maximize(
            sum(int_scores[pid] * x[pid_to_idx[pid]] for pid in path_ids)
        )

        # Greedy warm-start hint
        if self.hint_from_greedy:
            greedy_ids = self._greedy_hint(paths, hypergraph, raw_scores)
            for i, pid in enumerate(path_ids):
                model.add_hint(x[i], 1 if pid in greedy_ids else 0)

        # Solver parameters
        solver = cp_model.CpSolver()
        if self.time_limit is not None:
            solver.parameters.max_time_in_seconds = self.time_limit
        if self.n_workers is not None:
            solver.parameters.num_workers = self.n_workers
        if self.mip_gap > 0:
            solver.parameters.relative_gap_limit = self.mip_gap

        status = solver.solve(model)

        status_name = solver.status_name(status)
        selected_paths: List[AllocationPath] = []

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            selected_paths = [
                paths[i]
                for i in range(len(paths))
                if solver.value(x[i]) == 1
            ]

        elapsed = time.perf_counter() - t0
        result = SolverResult(
            selected_paths=selected_paths,
            lp_upper_bound=None,
            solve_time_seconds=elapsed,
            solver_name=self.name,
            metadata={
                "status": status_name,
                "objective_value": solver.objective_value,
                "best_bound": solver.best_objective_bound,
                "wall_time": solver.wall_time,
            },
        )
        return _build_schedule_result(result, all_demands, objective)

    def _greedy_hint(
        self,
        paths: List[AllocationPath],
        hypergraph: ConflictHypergraph,
        scores: Dict[str, float],
    ) -> Set[str]:
        sorted_paths = sorted(paths, key=lambda p: scores[p.path_id], reverse=True)
        selected: Set[str] = set()
        blocked: Set[str] = set()
        for p in sorted_paths:
            if p.path_id not in blocked:
                selected.add(p.path_id)
                blocked.update(hypergraph.conflicts_of(p.path_id))
        return selected


# ---------------------------------------------------------------------------
# 6. NetworkX graph-based solver
# ---------------------------------------------------------------------------

class NetworkXSolver(MWISSolver):
    """
    MWIS solver using NetworkX.

    Strategy: project the hypergraph onto a standard pairwise conflict
    graph (one edge per conflicting pair of paths), then solve MWIS via
    NetworkX's approximation algorithms or an exact branch-and-bound
    on the complement graph's maximum clique.

    NetworkX is free and pip-installable but its exact MWIS via
    max-clique is exponential.  For production use, combine with
    the 'strategy' parameter:

      "greedy_independent_set"  — O(V+E), fast approximation
      "max_clique_exact"        — exact on complement graph (slow for |V|>100)
      "ramsey"                  — Ramsey-based approximation, good middle ground

    Install: pip install networkx

    Parameters
    ----------
    strategy : str
        One of "greedy_independent_set", "ramsey", "max_clique_exact".
    seed : int | None
        For reproducibility of randomised strategies.
    """
    name = "NetworkXSolver"

    def __init__(
        self,
        strategy: str = "ramsey",
        seed: Optional[int] = None,
    ):
        self.strategy = strategy
        self.seed = seed

    def solve(
        self,
        hypergraph: ConflictHypergraph,
        objective: ObjectiveFunction,
        all_demands: List[Demand],
    ) -> ScheduleResult:
        try:
            import networkx as nx
        except ImportError:
            raise ImportError(
                "NetworkX is required for NetworkXSolver.\n"
                "Install with: pip install networkx"
            )

        t0 = time.perf_counter()
        paths = list(hypergraph.vertices.values())
        scores = {p.path_id: objective(p) for p in paths}

        # Build pairwise conflict graph G
        # Nodes = path_ids, edges = conflicting pairs
        G = nx.Graph()
        for p in paths:
            G.add_node(p.path_id, weight=max(1, int(scores[p.path_id] * 1000)))

        for edge in hypergraph.edges:
            pids = list(edge.path_ids)
            for i in range(len(pids)):
                for j in range(i + 1, len(pids)):
                    G.add_edge(pids[i], pids[j])

        selected_ids: Set[str] = set()

        if self.strategy == "greedy_independent_set":
            # NetworkX approximation — guaranteed independent set
            ind_set = nx.approximation.maximum_independent_set(G)
            selected_ids = set(ind_set)

        elif self.strategy == "ramsey":
            # Ramsey-based: finds independent set via graph colouring
            # Use weight-guided greedy as NetworkX has no weighted MIS
            selected_ids = self._weighted_greedy_mis(G, scores)

        elif self.strategy == "max_clique_exact":
            # MWIS ≡ max weight clique on complement graph
            complement = nx.complement(G)
            # Add weights to complement
            for node in complement.nodes:
                complement.nodes[node]["weight"] = G.nodes[node]["weight"]
            clique, _ = nx.max_weight_clique(complement, weight="weight")
            selected_ids = set(clique)

        else:
            raise ValueError(
                f"Unknown NetworkX strategy: {self.strategy!r}. "
                "Choose: 'greedy_independent_set', 'ramsey', 'max_clique_exact'"
            )

        # Validate independence (safety check — greedy approx can fail on hyperedges)
        selected_ids = self._repair_to_independent(selected_ids, hypergraph, scores)

        selected_paths = [p for p in paths if p.path_id in selected_ids]
        elapsed = time.perf_counter() - t0

        result = SolverResult(
            selected_paths=selected_paths,
            lp_upper_bound=None,
            solve_time_seconds=elapsed,
            solver_name=self.name,
            metadata={"strategy": self.strategy, "graph_nodes": G.number_of_nodes(),
                      "graph_edges": G.number_of_edges()},
        )
        return _build_schedule_result(result, all_demands, objective)

    def _weighted_greedy_mis(
        self, G, scores: Dict[str, float]
    ) -> Set[str]:
        """Weight-aware greedy independent set on G."""
        remaining = set(G.nodes)
        selected: Set[str] = set()
        # Sort by score desc
        order = sorted(remaining, key=lambda n: scores.get(n, 0), reverse=True)
        for node in order:
            if node in remaining:
                selected.add(node)
                # Remove node and all its neighbours
                remaining -= {node} | set(G.neighbors(node))
        return selected

    def _repair_to_independent(
        self,
        selected_ids: Set[str],
        hypergraph: ConflictHypergraph,
        scores: Dict[str, float],
    ) -> Set[str]:
        """Remove lowest-weight violating paths until independent set is valid."""
        selected = set(selected_ids)
        while not hypergraph.is_independent_set(selected):
            # Find first violated edge
            for edge in hypergraph.edges:
                violators = edge.path_ids & selected
                if len(violators) > 1:
                    # Drop the lowest-score violator
                    worst = min(violators, key=lambda pid: scores.get(pid, 0))
                    selected.discard(worst)
                    break
        return selected


# ---------------------------------------------------------------------------
# 7. Hexaly Optimizer solver
# ---------------------------------------------------------------------------

class HexalySolver(MWISSolver):
    """
    MWIS solver using Hexaly Optimizer.

    Hexaly is a commercial-grade hybrid solver combining local search,
    constraint propagation, and mathematical programming. It excels at
    large combinatorial problems and often finds near-optimal solutions
    faster than pure ILP solvers.

    Requires a Hexaly license (free academic / trial licenses available).
    Install: pip install hexaly

    Parameters
    ----------
    time_limit_seconds : float
        Wall-clock budget for the solver (default 30s).
    iteration_limit : int | None
        Maximum number of Hexaly iterations.  None = unlimited.
    verbosity : int
        Hexaly console output level: 0=silent, 1=normal, 2=verbose.
    """
    name = "HexalySolver"

    def __init__(
        self,
        time_limit_seconds: float = 30.0,
        iteration_limit: Optional[int] = None,
        verbosity: int = 0,
    ):
        self.time_limit = time_limit_seconds
        self.iteration_limit = iteration_limit
        self.verbosity = verbosity

    def solve(
        self,
        hypergraph: ConflictHypergraph,
        objective: ObjectiveFunction,
        all_demands: List[Demand],
    ) -> ScheduleResult:
        try:
            import hexaly.optimizer as hx
        except ImportError:
            raise ImportError(
                "Hexaly Optimizer is required for HexalySolver.\n"
                "Install with: pip install hexaly\n"
                "A license is also required — see https://www.hexaly.com"
            )

        t0 = time.perf_counter()
        paths = list(hypergraph.vertices.values())
        path_ids = [p.path_id for p in paths]
        n = len(paths)
        scores = {p.path_id: objective(p) for p in paths}

        # Build pairwise conflict matrix for hyperedge constraints
        # Hexaly works with pairwise constraints, so we expand all hyperedges
        conflict_pairs: Set[tuple] = set()
        for edge in hypergraph.edges:
            pids = sorted(edge.path_ids)
            for i in range(len(pids)):
                for j in range(i + 1, len(pids)):
                    conflict_pairs.add((pids[i], pids[j]))

        pid_to_idx = {pid: i for i, pid in enumerate(path_ids)}

        with hx.HexalyOptimizer() as optimizer:
            # Suppress output if verbosity = 0
            optimizer.param.verbosity = self.verbosity

            m = optimizer.model

            # Decision variables: x[i] ∈ {0, 1}
            x = [m.bool() for _ in range(n)]

            # Conflict constraints: x[i] + x[j] ≤ 1 for every conflicting pair
            for pid1, pid2 in conflict_pairs:
                i = pid_to_idx[pid1]
                j = pid_to_idx[pid2]
                m.constraint(x[i] + x[j] <= 1)

            # Objective: maximise weighted sum
            score_list = [scores[pid] for pid in path_ids]
            obj_expr = m.sum(
                score_list[i] * x[i] for i in range(n)
            )
            m.maximize(obj_expr)
            m.close()

            # Time / iteration limits
            optimizer.param.time_limit = int(self.time_limit)
            if self.iteration_limit is not None:
                optimizer.param.iteration_limit = self.iteration_limit

            optimizer.solve()

            # Extract solution
            selected_paths: List[AllocationPath] = []
            try:
                sol = optimizer.solution
                selected_paths = [
                    paths[i]
                    for i in range(n)
                    if sol.get_int_value(x[i]) == 1
                ]
                obj_value = sol.get_double_value(obj_expr)
            except Exception:
                # If no feasible solution found within limit
                obj_value = 0.0

        elapsed = time.perf_counter() - t0
        result = SolverResult(
            selected_paths=selected_paths,
            lp_upper_bound=None,
            solve_time_seconds=elapsed,
            solver_name=self.name,
            metadata={
                "time_limit": self.time_limit,
                "objective_value": obj_value,
                "n_conflict_pairs": len(conflict_pairs),
            },
        )
        return _build_schedule_result(result, all_demands, objective)
