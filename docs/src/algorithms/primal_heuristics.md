```@meta
CurrentModule = Vertigo
```

# Primal heuristics

A node of the [search tree](@ref "Branch-cut-and-price") can only be closed
by its bound once an integer solution, the incumbent, is known. The sooner a
good one is found, the fewer nodes are explored. Vertigo has four sources of
integer solutions: a solution you know before the search, your own
heuristic called at each node, a heuristic that solves the master with
integer columns, and the master LP solutions that happen to be integral.

With the notation of the [home page](@ref "The problem it solves"): each
source proposes a value, and ``z_{IP}`` keeps the best.

```@setup heuristics
using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "..", "VertigoDoc.jl"))
include(joinpath(@__DIR__, "..", "views.jl"))
```

## Overview

```@example heuristics
flowchart([ # hide
    node("init", "Known solution: first incumbent", 300, 30; kind = "start", href = "#Known-solution"), # hide
    node("ev", "Evaluate a node", 300, 115; href = "#Integral-master-solutions"), # hide
    node("op", "Node stays open?", 300, 205; kind = "decision", width = 140), # hide
    node("cb", "Your heuristic", 300, 295; href = "#Your-heuristic"), # hide
    node("rm", "Restricted master IP heuristic", 300, 380; href = "#Restricted-master-IP-heuristic"), # hide
    node("br", "Branch", 300, 460; kind = "end"), # hide
], [ # hide
    edge("init", "ev"), edge("ev", "op"), edge("op", "cb", "yes"), edge("cb", "rm"), edge("rm", "br"), # hide
    edge("op", "ev", "no: next node"; back = true, bend = -260), # hide
    edge("br", "ev", "next node"; back = true, bend = 230), # hide
], height = 530) # hide
```

Every solution found is kept if it improves ``z_{IP}`` by more than the
tolerance `tol`.

## Known solution

`initial_solution` in [`BranchCutPriceConfig`](@ref) gives a solution known
before the search: a dictionary from your variables to their values,
missing variables at 0. It becomes the first incumbent, so the search can
prune nodes from the start. Vertigo computes its cost itself, and throws an
`ArgumentError` if it violates a constraint of the master or of a
subproblem. With [identical](../generated/03_identical_machines.md) blocks,
give a vector of dictionaries, one per copy used (for instance one per
machine copy); they add up to the solution.

On the [Quickstart](@ref) model, a solution of cost 69, and a time limit of
zero so that the search stops before doing anything:

```@example heuristics
data = VertigoDoc.small_gap()
model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
x = model[:x]
known = Dict(x[1, t] => 1.0 for t in (1, 2, 3, 6))
merge!(known, Dict(x[2, t] => 1.0 for t in (4, 5, 7)))
config = BranchCutPriceConfig(initial_solution = known, time_limit = 0.0)
result = run_branch_and_price(BranchCutPriceWorkspace(decomposition, config))
@assert result.incumbent.obj_value ≈ 69 # hide
(result.status, result.incumbent.obj_value)
```

!!! details "The model (`VertigoDoc.gap_model`)"
    ```@example
    using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "..", "models", "gap_model.jl"), String))) # hide
    ```

A solution that assigns task 1 twice is refused:

```@example heuristics
model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
x = model[:x]
wrong = Dict(x[1, t] => 1.0 for t in (1, 2, 3, 6))
merge!(wrong, Dict(x[2, t] => 1.0 for t in (1, 4, 5, 7)))
config = BranchCutPriceConfig(initial_solution = wrong)
message = try
    run_branch_and_price(BranchCutPriceWorkspace(decomposition, config))
catch err
    sprint(showerror, err)
end
@assert occursin("assign", message) # hide
message
```

## Integral master solutions

When the master LP solution of a column generation iteration is integral,
it is an integer solution, and it is proposed as incumbent at once. Nothing
to set.

## Your heuristic

`primal_heuristic` is a function called at each node that stays open, just
before branching, with the master LP solution as a dictionary from your
variables to their values. It returns a solution in the same form as
`initial_solution`, or `nothing`. The solution is checked and costed like a
known one. A typical heuristic rounds the master solution, or fixes the
nearly integral variables and solves the rest. The tutorial
[Starting from known solutions](../generated/07_external_solutions.md)
writes one.

## Restricted master IP heuristic

On by default (`rmp_heuristic`). At each open node, after your heuristic,
the master is solved as an integer program over the columns generated so
far, with the solver of the master, within `rmp_time_limit` seconds (60 by
default). Why it works: the columns already hold good machine loads, and
picking a combination of them is a small set-partitioning problem. It
finds no solution when the right columns have not been generated, and its
cost grows with the number of columns.

## Settings

| Setting | Step |
|:---|:---|
| `initial_solution` | [Known solution](@ref) |
| `primal_heuristic` | [Your heuristic](@ref) |
| `rmp_heuristic`, `rmp_time_limit` | [Restricted master IP heuristic](@ref) |
| `tol` | improvement needed to replace the incumbent |

All in [`BranchCutPriceConfig`](@ref); see [Options](@ref).

## Limits

- The heuristics run only in branch-and-price, not in a column generation
  run.

!!! warning "Not with a pricer set by `set_pricer!`"
    When a subproblem is priced by your function or by `KnapsackPricer`, a
    known solution, or one returned by your heuristic, makes the search throw
    a `MethodError`: the check of the solution reads the subproblem model,
    which the pricer replaced
    ([issue #182](https://github.com/nablarise/Vertigo.jl/issues/182)).
    Use one or the other.

- The incumbent gives its value, not the values of your variables.
