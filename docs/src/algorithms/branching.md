```@meta
CurrentModule = Vertigo
```

# Branching

When a node of the [search tree](@ref "Branch-cut-and-price") stays open,
it is split in two. Vertigo branches on your original variables, not on the
columns: a constraint such as ``x_{k,t} \le 0`` is a row of the master that
the pricing problems see as a cost change, so they keep their structure.
This page says how the variable is chosen and what happens when none can be.

With the notation of the [home page](@ref "The problem it solves"): the value
of an original variable in the master solution is recovered from the
columns, ``\bar x^k = \sum_{q \in Q^k} x^k_q\, \lambda_q``.

```@setup branching
using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "..", "VertigoDoc.jl"))
include(joinpath(@__DIR__, "..", "views.jl"))
```

## Overview

```@example branching
flowchart([ # hide
    node("ms", "Master LP solution at the node", 300, 30; kind = "start", href = "#Project-on-your-variables"), # hide
    node("pj", "Project on your variables", 300, 115; href = "#Project-on-your-variables"), # hide
    node("fr", "A fractional integer variable?", 300, 210; kind = "decision", width = 200, href = "#Choose-the-variable"), # hide
    node("ch", "Choose the variable", 140, 310; href = "#Choose-the-variable"), # hide
    node("kids", "Two children: x ≤ ⌊x̄⌋, x ≥ ⌈x̄⌉", 140, 395; kind = "end", href = "#Create-the-children"), # hide
    node("no", "Nothing to branch on", 470, 310; kind = "end", href = "#When-nothing-can-be-branched-on"), # hide
], [ # hide
    edge("ms", "pj"), edge("pj", "fr"), edge("fr", "ch", "yes"), edge("ch", "kids"), # hide
    edge("fr", "no", "no"), # hide
], height = 460) # hide
```

## Project on your variables

The master solution is in columns; branching needs it in your variables.
Each integer original variable gets ``\bar x`` from the columns that contain
it. Only variables declared integer or binary in your JuMP model are
candidates.

## Choose the variable

The default rule picks the **most fractional** variable: the one whose
fractional part is closest to one half, ignoring parts within ``10^{-6}`` of
an integer. Why: the two children then move the master solution the most.
It is set with `branching_strategy` in [`BranchCutPriceConfig`](@ref), whose
default is `Vertigo.Branching.MostFractionalBranching()` (not exported).

## Create the children

One child adds ``x \le \lfloor \bar x \rfloor``, the other
``x \ge \lceil \bar x \rceil``, as rows of the master on the columns. A
column generated later, anywhere in the tree, gets its coefficient in the
rows of the nodes it enters. Each child inherits its parent's bound.

## When nothing can be branched on

If every integer original variable is integral, there are two cases:

- the columns are integral too: the master solution is an integer solution,
  and the node is closed as feasible
- the columns are fractional although the projection is integral: this
  happens with [identical](../generated/03_identical_machines.md) blocks, whose columns can mix
  while their sum stays integral. Vertigo cannot branch there; the node
  keeps its bound, and the run ends with status `BRANCHING_INCOMPLETE` if
  such a node could change the result

## Example

GAP instance a10100, the first branching decisions with `log_level = 2`
(three nodes). The chosen variables vary between runs: several are often
equally fractional.

```@example branching
data = VertigoDoc.a10100()
model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
config = BranchCutPriceConfig(log_level = 2, node_limit = 3)
result = run_branch_and_price(BranchCutPriceWorkspace(decomposition, config))
nothing # hide
```

!!! details "The model (`VertigoDoc.gap_model`)"
    ```@example
    using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "..", "models", "gap_model.jl"), String))) # hide
    ```

## Strong branching

!!! warning "Strong branching fails with HiGHS 1.29"
    Vertigo also ships a strong branching strategy, which probes several
    candidate variables (first by solving the master LP of each child, then
    by a few column generation iterations) and keeps the one that raises the
    bounds most, learning pseudocosts as it goes. With HiGHS.jl 1.29 it
    stops at the first probe with the error *"Column … is missing a value
    for `MOI.VariableBasisStatus`"*. It is not executed on this site.

The configuration, not executed here:

```julia
strong = Vertigo.Branching.MultiPhaseStrongBranching(;
    max_candidates = 20,          # candidates kept, by pseudocost estimate
    phases = [
        Vertigo.Branching.LPProbePhase(keep_fraction = 0.25),
        Vertigo.Branching.CGProbePhase(max_cg_iterations = 10, lookahead = 8),
    ],
    reliability_threshold = 8,    # probes before a pseudocost is trusted
)
config = BranchCutPriceConfig(branching_strategy = strong)
```

## Settings

| Setting | Step |
|:---|:---|
| `branching_strategy` | [Choose the variable](@ref) |
| `tol` | integrality tolerance of the node test |
| `log_level` | `2` prints each branching constraint |

All in [`BranchCutPriceConfig`](@ref); see [Options](@ref).

## Limits

- Branching is on integer original variables only; there is no branching
  on the multiplicity of identical blocks, nor on columns. See
  [When nothing can be branched on](@ref).
- Writing your own rule means extending unexported functions; see the
  [developer manual](../developers/concepts.md).
