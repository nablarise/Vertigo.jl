```@meta
CurrentModule = Vertigo
```

# Subgradient warm start

Column generation spends its first iterations with poor duals, solving a
master LP each time to get them. The subgradient warm start finds good duals
without the master LP: it moves them step by step in the direction that
raises the dual bound, pricing the subproblems at each point. The columns it
meets enter the master, and [column generation](@ref "Column generation")
then starts from them with Phase 0 and converges to the same bound. Use it
when pricing is fast compared to the master LP.

With the notation of the [home page](@ref "The problem it solves"):
``z_{DB}(\pi)`` is a concave function of the duals ``\pi``, and any point
``\pi`` gives a valid bound.

```@setup subgradient
using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "..", "VertigoDoc.jl"))
include(joinpath(@__DIR__, "..", "views.jl"))
```

## Overview

```@example subgradient
flowchart([ # hide
    node("st", "Starting duals", 300, 30; kind = "start", href = "#Starting-duals"), # hide
    node("pr", "Price every subproblem at π", 300, 115; href = "#Price-and-bound"), # hide
    node("bd", "Bound z_DB(π), keep the best", 300, 200; href = "#Price-and-bound"), # hide
    node("sp", "Step along the subgradient", 300, 285; href = "#Step"), # hide
    node("p0", "Phase 0 of column generation", 300, 380; kind = "end", href = "#When-it-stops"), # hide
], [ # hide
    edge("st", "pr"), edge("pr", "bd"), edge("bd", "sp"), # hide
    edge("sp", "pr", "no stop condition"; back = true, bend = -260), # hide
    edge("sp", "p0", "stop"), # hide
], height = 450) # hide
```

## Starting duals

Each linking constraint starts at the smallest cost per unit among the
variables that cover it, so that no variable looks improving at first. The
convexity duals stay at zero, except for a subproblem with a setup
variable.

## Price and bound

Each subproblem is priced at ``\pi`` exactly as in a
[column generation iteration](@ref "Price every subproblem"); its best
solution enters the master as a column even if it does not look improving,
because the master LP has not judged it yet. The values give
``z_{DB}(\pi)``, and the best point so far is kept.

## Step

The subgradient ``g`` of ``z_{DB}`` at ``\pi`` is how much each linking
constraint is violated by the subproblem solutions, each counted with the
multiplicity the bound gives it. The duals move along a deflected direction
``d \leftarrow g + 0.7\, d``, with the step

```math
t = \frac{z^{target} - z_{DB}(\pi)}{\lVert d \rVert^2},
\qquad
z^{target} = z^{best} + \delta \max(1, |z^{best}|)
```

where:

- ``z^{best}``: the best bound so far
- ``\delta``: a guess of the remaining relative gap, 20% at first, halved
  after 10 iterations without progress (and the duals go back to the best
  point)
- ``z^{target}`` is capped at the incumbent value inside branch-and-price

Then each dual is projected on the sign its constraint allows. Why
deflection: the plain subgradient zig-zags between constraints; keeping
part of the last direction follows the valley instead.

## When it stops

- `subgradient_iterations` iterations, or `max_cg_iterations` if smaller
- the gap guess ``\delta`` falls below ``10^{-6}``: the bound no longer moves
- a subproblem is infeasible (the run ends with `subproblem_infeasible`)
- the bound reaches the incumbent (the node is pruned)
- the time limit

**Hands to Phase 0**: the columns it generated, and the master LP takes
over. It runs only in the first column generation of a workspace: the next
ones — cut rounds, tree nodes — start from the columns and the master
basis already there.

## Example

The model of the [Quickstart](@ref), with 20 subgradient iterations, reaches
the same bound as plain column generation:

```@example subgradient
data = VertigoDoc.small_gap()
model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
config = ColGenConfig(silent = true, subgradient_iterations = 20)
result = run_col_gen(decomposition, config)
@assert result.status == optimal # hide
@assert result.incumbent_dual_bound ≈ 63 # hide
(result.status, result.incumbent_dual_bound)
```

!!! details "The model (`VertigoDoc.gap_model`)"
    ```@example
    using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "..", "models", "gap_model.jl"), String))) # hide
    ```

On a larger instance the time saved can be large; the
[welcome tour](../generated/08_welcome_tour.md) measures it.

## Settings

| Setting | Step |
|:---|:---|
| `subgradient_iterations` | the number of iterations, 0 (off) by default; [When it stops](@ref) |
| `max_cg_iterations` | caps the iterations too |
| `time_limit` | [When it stops](@ref) |

All in [`ColGenConfig`](@ref); see [Options](@ref).

## Limits

- The bound must be finite for every ``\pi``: every subproblem needs a
  finite upper multiplicity ``U^k``, and every pure master variable finite
  bounds. Otherwise the run throws an `ArgumentError`. It names a pure
  master variable by its index in the master model, not by its name in
  your JuMP model.
- Smoothing is idle during the warm start, and starts with the master LP.
