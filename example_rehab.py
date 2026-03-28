"""
example_rehab.py
================
End-to-end demonstration of hyperscheduler for a rehabilitation
clinic scheduling problem.

Domain
------
  R_1 — Treatment rooms (primary resource, 3 rooms)
  R_2 — Therapists / providers (secondary resource, 4 providers)

Demands
-------
  - 10 individual patient sessions (1-hour treatments)
  - 1 group physiotherapy class (1.5h, cap_min=3, cap_max=6 patients)

Constraints
-----------
  - 8-hour working day [0, 8]
  - 30-min lunch break for providers [12:00-12:30] → modelled as [4, 4.5] hours
  - 15-min room turnover buffer between sessions
  - Provider-room affinities
  - Each demand has different priorities (urgent vs routine)

Run
---
    python example_rehab.py
"""

from hyperscheduler import (
    TimeWindow, Resource, Demand, GroupDemand,
    ConstraintGroup, MinimumBufferConstraint, ShiftBoundaryConstraint,
    SchedulingPipeline, ObjectiveFunction, ObjectiveWeights,
    BankSizeTuner,
)

# -------------------------------------------------------------------------
# 1.  Define the time horizon (8-hour day, units = hours)
# -------------------------------------------------------------------------
HORIZON = 8.0

# -------------------------------------------------------------------------
# 2.  Define Resources
# -------------------------------------------------------------------------

# Tier-1: Rooms (available all day with a 30-min midday cleaning gap)
room_windows = [TimeWindow(0, 4.0), TimeWindow(4.5, 8.0)]

room_A = Resource(name="Room-A", tier=1, available_windows=room_windows[:])
room_B = Resource(name="Room-B", tier=1, available_windows=room_windows[:])
room_C = Resource(name="Room-C", tier=1, available_windows=room_windows[:])

# Tier-2: Providers (each has a personal lunch break modelled as a gap)
def provider_windows(lunch_start):
    return [TimeWindow(0, lunch_start), TimeWindow(lunch_start + 0.5, 8.0)]

prov_alice = Resource(
    name="Alice",  tier=2,
    available_windows=provider_windows(3.5),   # lunch 3:30–4:00
    affinity_ids={room_A.resource_id, room_B.resource_id},  # Alice works in A or B
)
prov_bob = Resource(
    name="Bob",    tier=2,
    available_windows=provider_windows(4.0),   # lunch 4:00–4:30
    affinity_ids={room_B.resource_id, room_C.resource_id},
)
prov_carol = Resource(
    name="Carol",  tier=2,
    available_windows=provider_windows(3.0),
    affinity_ids={room_A.resource_id, room_C.resource_id},
)
prov_dave = Resource(
    name="Dave",   tier=2,
    available_windows=provider_windows(4.5),
    # Dave works in any room — no affinity restriction
)

resources_by_tier = {
    1: [room_A, room_B, room_C],
    2: [prov_alice, prov_bob, prov_carol, prov_dave],
}

# -------------------------------------------------------------------------
# 3.  Define Individual Demands (patient sessions)
# -------------------------------------------------------------------------

# Helper: eligible tiers are empty → any resource of that tier is fine
individual_sessions = []
session_specs = [
    ("Patient-01", 1.0, 3.0),   # (name, duration_hrs, priority)
    ("Patient-02", 1.0, 2.5),
    ("Patient-03", 0.5, 2.0),
    ("Patient-04", 1.5, 1.5),
    ("Patient-05", 1.0, 3.0),
    ("Patient-06", 0.5, 2.0),
    ("Patient-07", 1.0, 1.0),
    ("Patient-08", 2.0, 2.5),   # long session
    ("Patient-09", 1.0, 3.0),
    ("Patient-10", 0.5, 1.5),
]

for name, dur, pri in session_specs:
    d = Demand(
        name=name,
        duration=dur,
        priority=pri,
        buffer_after=0.25,   # 15-min room turnover
        eligible_resources={},   # any room, any provider
    )
    individual_sessions.append(d)

# -------------------------------------------------------------------------
# 4.  Define a Group Demand (group physio class)
#     Requires 3–6 patients, same room, same provider, 1.5 hours
# -------------------------------------------------------------------------

# A subset of patients are candidates for the group class
group_candidate_ids = {
    individual_sessions[2].demand_id,   # Patient-03
    individual_sessions[5].demand_id,   # Patient-06
    individual_sessions[6].demand_id,   # Patient-07
    individual_sessions[9].demand_id,   # Patient-10
    # We add a couple extra candidates not in individual_sessions
}

# Add two extra candidates who *only* do the group session
extra_candidates = []
for i, (name, pri) in enumerate([("Group-Cand-A", 2.0), ("Group-Cand-B", 1.5)]):
    d = Demand(name=name, duration=1.5, priority=pri, buffer_after=0.25)
    extra_candidates.append(d)
    group_candidate_ids.add(d.demand_id)

group_physio = GroupDemand(
    name="Group-Physio",
    duration=1.5,
    priority=4.0,            # high-priority group session
    buffer_after=0.25,
    cap_min=3,
    cap_max=6,
    member_demand_ids=group_candidate_ids,
    eligible_resources={},   # any room + provider
)

all_demands = individual_sessions + extra_candidates + [group_physio]

# -------------------------------------------------------------------------
# 5.  Define Constraints
# -------------------------------------------------------------------------

shifts = [TimeWindow(0, 8.0)]  # single 8-hour shift

constraints = (
    ConstraintGroup.default()
    .add(MinimumBufferConstraint(extra_buffer=0.0))   # buffer_after on demand handles it
    .add(ShiftBoundaryConstraint(shifts=shifts))
)

# -------------------------------------------------------------------------
# 6.  Custom Objective: blend demand priority + resource preference
#     (prefer Alice and Carol as senior therapists)
# -------------------------------------------------------------------------

resource_preferences = {
    prov_alice.resource_id: 0.5,
    prov_carol.resource_id: 0.3,
}

objective = ObjectiveFunction(
    weights=ObjectiveWeights(
        w_demand=1.0,
        w_resource=0.2,
        w_fill=0.1,
    ),
    resource_preferences=resource_preferences,
)

# -------------------------------------------------------------------------
# 7.  Run the pipeline
# -------------------------------------------------------------------------

print("=" * 60)
print("  HyperScheduler — Rehab Clinic Demo")
print("=" * 60)

pipeline = SchedulingPipeline(
    resources_by_tier=resources_by_tier,
    demands=all_demands,
    constraints=constraints,
    horizon=HORIZON,
    objective=objective,
    time_step=0.25,   # 15-minute granularity
    seed=42,
)

# Run with all solvers and compare
print("\n--- Running all solvers on bank_size=150 ---")
results = pipeline.run_all_solvers(bank_size=150, verbose=True)

print("\n--- Solver comparison ---")
for name, r in results.items():
    lp_str = f"  K_LP={r.kpi_lp:.3f}" if r.kpi_lp else ""
    print(f"  {name:8s}: KPI={r.kpi:.4f}{lp_str}  "
          f"scheduled={len(r.scheduled_nodes)}  "
          f"unscheduled={len(r.unscheduled_demands)}")

# -------------------------------------------------------------------------
# 8.  Inspect best result
# -------------------------------------------------------------------------
best_result = max(results.values(), key=lambda r: r.total_weight)
print(f"\n--- Best result ({best_result.solver_name}) ---")
for node in sorted(best_result.scheduled_nodes, key=lambda n: n.start_time):
    res_str = " | ".join(
        f"R{t}:{r.name}" for t, r in sorted(node.assigned_resources.items())
    )
    print(f"  {node.start_time:4.2f}–{node.end_time:4.2f}  "
          f"{node.demand.name:<18s}  {res_str}")

if best_result.unscheduled_demands:
    print("\n  Unscheduled:")
    for d in best_result.unscheduled_demands:
        print(f"    - {d.name} (priority={d.priority})")

print(f"\n  KPI = {best_result.kpi:.4f}")
print(f"  Pipeline summary: {pipeline.summary()}")

# -------------------------------------------------------------------------
# 9.  Optional: Bank size tuning (uncomment to run)
# -------------------------------------------------------------------------
# print("\n--- Bank size tuning (100 iterations) ---")
# tuning = pipeline.tune_bank_size(min_iterations=100, verbose=True)
# print(tuning.summary())
# pipeline.plot_tuning(tuning, save_path="convergence.png")
