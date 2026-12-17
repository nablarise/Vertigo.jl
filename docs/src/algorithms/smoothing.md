```@meta
CurrentModule = Vertigo
```

# Dual smoothing

The duals of a restricted master jump from one extreme point to another as
columns come in, and columns priced at such extreme duals are often useless
a few iterations later. Smoothing prices the subproblems at a point between
the best duals seen so far and the new ones instead, which damps the jumps
and usually saves iterations. It changes the path of
[column generation](@ref "Column generation"), never its result: the bound
at convergence is the same.

With the notation of the [home page](@ref "The problem it solves"): ``\pi``
stands for all the duals of the master, those of the convexity constraints
included.

```@setup smooth
using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "..", "VertigoDoc.jl"))
include(joinpath(@__DIR__, "..", "views.jl"))
```

## Overview

Smoothing acts inside the pricing step of each
[iteration](@ref "One iteration").

```@example smooth
flowchart([ # hide
    node("out", "Master duals π_out", 300, 30; kind = "start", href = "#Separation-point"), # hide
    node("sep", "Separation point\nπ_sep between center and π_out", 300, 115; href = "#Separation-point"), # hide
    node("pr", "Price at π_sep", 300, 200; href = "#Separation-point"), # hide
    node("mp", "Improving at π_out?", 300, 295; kind = "decision", width = 150, href = "#Misprice"), # hide
    node("ce", "Move the center", 300, 390; href = "#Stability-center"), # hide
    node("al", "Adjust α for the next iteration", 300, 470; href = "#Automatic-adjustment-of-α", kind = "end"), # hide
], [ # hide
    edge("out", "sep"), edge("sep", "pr"), edge("pr", "mp"), # hide
    edge("mp", "ce", "yes, or α = 0"), edge("ce", "al"), # hide
    edge("mp", "sep", "no: misprice, reduce α"; back = true, bend = -260), # hide
], height = 540) # hide
```

## Separation point

The subproblems are priced at

```math
\pi^{sep} = \alpha\, \pi^{center} + (1 - \alpha)\, \pi^{out}
```

where:

- ``\pi^{out}``: the duals of the master LP just solved
- ``\pi^{center}``: the stability center, the best duals so far (below)
- ``\alpha \in [0, 1)``: the smoothing coefficient, `smoothing_alpha` in
  [`ColGenConfig`](@ref); 0, the default, turns smoothing off

Why it helps: ``\pi^{center}`` has already given a good dual bound, and the
optimal duals are usually closer to it than to ``\pi^{out}``. Columns priced
nearer to them are the ones the final master needs.

## Misprice

A column priced at ``\pi^{sep}`` must still improve the master at the real
duals ``\pi^{out}``. When no column does, the iteration has mispriced: the
smoothing reduces ``\alpha`` and the pricing runs again. After ``j``
misprices the coefficient is ``\max(0,\ 1 - j\,(1 - \alpha))``, and after
`max_misprice_iterations` misprices (10 by default) it is 0, so the pricing
runs at ``\pi^{out}`` and the result is exact.

**Stops** when a column improves the master at ``\pi^{out}``, or when
``\alpha`` has reached 0.

## Stability center

The center is the separation point that gave the best dual bound so far: a
point where the bound improved is a better guess of the optimal duals. It is
reset when column generation changes [phase](column_generation.md#Overview), because the
objective, and so the duals, change with the phase.

## Automatic adjustment of α

After each iteration, the coefficient is tuned from the subgradient ``g`` of
the dual bound at the separation point: if ``g`` points from the center
towards ``\pi^{out}`` (``g^\top(\pi^{out} - \pi^{center}) > 0``), the bound
still grows in that direction and ``\alpha`` decreases by 0.1; otherwise it
grows by a tenth of its distance to 1. The value you set is only the
starting point. The `al` column of the log shows it.

## Example

The model of the [Quickstart](@ref), with ``\alpha = 0.5``. The bound is the
same as without smoothing, 63, and the `al` column moves as the coefficient
adapts:

```@example smooth
data = VertigoDoc.small_gap()
model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
result = run_col_gen(decomposition, ColGenConfig(smoothing_alpha = 0.5))
@assert result.incumbent_dual_bound ≈ 63 # hide
result.incumbent_dual_bound
```

!!! details "The model (`VertigoDoc.gap_model`)"
    ```@example
    using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "..", "models", "gap_model.jl"), String))) # hide
    ```

Whether smoothing saves iterations depends on the instance; the
[welcome tour](../generated/08_welcome_tour.md) compares it on a larger one.

## Settings

| Setting | Step |
|:---|:---|
| `smoothing_alpha` | [Separation point](@ref); starting value of the [adjustment](@ref "Automatic adjustment of α") |
| `max_misprice_iterations` | [Misprice](@ref) |

Both in [`ColGenConfig`](@ref); see [Options](@ref).

## Limits

- Smoothing is not applied during the
  [subgradient warm start](@ref "Subgradient warm start"), which chooses its
  own duals.
- There is no other stabilization scheme: the coefficient is the only lever.
