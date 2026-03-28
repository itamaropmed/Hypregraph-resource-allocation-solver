# HyperScheduler

A hypergraph-based resource scheduling and allocation framework based on the paper
**"Efficient path-based scheduling and resource allocation"**.

## Installation

```bash
pip install pulp matplotlib numpy
```

Then open the `hyperscheduler/` folder in PyCharm as a project.

## Quick Start

```python
from hyperscheduler import (
    TimeWindow, Resource, Demand, GroupDemand,
    ConstraintGroup, SchedulingPipeline,
)

# 1. Define resources
room = Resource(name="Room-A", tier=1, available_windows=[TimeWindow(0, 8)])
provider = Resource(name="Alice", tier=2, available_windows=[TimeWindow(0, 8)])

# 2. Define demands
d1 = Demand(name="Patient-01", duration=1.0, priority=3.0)
group = GroupDemand(name="Group-Physio", duration=1.5, priority=4.0,
                    cap_min=3, cap_max=6,
                    member_demand_ids={d1.demand_id, ...})

# 3. Build pipeline and run
pipeline = SchedulingPipeline(
    resources_by_tier={1: [room], 2: [provider]},
    demands=[d1, group],
    constraints=ConstraintGroup.default(),
    horizon=8.0,
)
result = pipeline.run(bank_size=200, solver="sa")
print(f"KPI: {result.kpi:.3f}")
```

## Package Structure

```
hyperscheduler/
├── core/
│   ├── models.py          # Resource, Demand, GroupDemand, TimeWindow, ScheduleResult
│   └── constraints.py     # ConstraintGroup + all built-in constraints
├── paths/
│   └── generator.py       # Phase 1: PathGenerator → bank of AllocationPaths
├── hypergraph/
│   └── builder.py         # Phase 2: HypergraphBuilder → ConflictHypergraph
├── solvers/
│   ├── objective.py       # ObjectiveFunction (user-defined or default)
│   └── mwis.py            # Phase 3: Greedy, LP, ILP, SimulatedAnnealing
├── bank_tuner/
│   └── tuner.py           # BankSizeTuner with convergence plot
├── pipeline.py            # SchedulingPipeline (top-level orchestrator)
├── example_rehab.py       # Full rehab clinic demo
└── README.md
```

## Solvers

| Solver | Speed | Quality | Notes |
|--------|-------|---------|-------|
| `greedy` | Very fast | Good | Best for large real-time problems |
| `lp` | Fast | Upper bound | Theoretical ceiling W_LP* |
| `ilp` | Slow | Exact optimal | Requires PuLP; use time_limit |
| `sa` | Medium | Near-optimal | Recommended for production |

## Bank Size Tuning

```python
tuning = pipeline.tune_bank_size(min_iterations=100)
print(tuning.summary())
pipeline.plot_tuning(tuning, save_path="convergence.png")
```

## Adding Custom Constraints

```python
from hyperscheduler import Constraint, ConstraintGroup

class MyConstraint(Constraint):
    name = "MyConstraint"
    category = "problem"

    def check_node(self, demand, start_time, assigned_resources,
                   existing_nodes, horizon):
        # Your logic here
        return True

constraints = ConstraintGroup.default().add(MyConstraint())
```

## Adding Custom Objectives

```python
from hyperscheduler import ObjectiveFunction

# Lambda style
obj = ObjectiveFunction.from_lambda(lambda path: len(path.nodes) * 2.0)

# Weighted blend
from hyperscheduler import ObjectiveWeights
obj = ObjectiveFunction(
    weights=ObjectiveWeights(w_demand=1.0, w_resource=0.3, w_fill=0.1),
    resource_preferences={"resource-id-here": 0.5},
)
```
