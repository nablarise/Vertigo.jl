```@meta
CurrentModule = Vertigo
```

# Column generation

Column generation computes the bound of a decomposition: the value of the
master LP over all the columns, without ever writing them all. It is what
`run_col_gen` runs, and what every node of the
[branch-cut-and-price](@ref "Branch-cut-and-price") tree runs again. Read
this page to understand why a run stopped, what its bound means, and which
setting changes each step.

With the notation of the [home page](@ref "The problem it solves"): the
master LP is solved over the columns found so far, its duals ``\pi`` and
``\nu^k`` price the subproblems, and each solution with a negative reduced
cost ``\bar c^k(x)`` enters as a new column, until none is left.

```@setup cg
using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "..", "VertigoDoc.jl"))
include(joinpath(@__DIR__, "..", "views.jl"))
```

## Overview

A run goes through phases. Each phase repeats the same iteration (solve the
master LP, price, add columns) and differs only in the objective of the
master. Click a box to go to its section.

```@example cg
flowchart([ # hide
    node("m", "Restricted master", 300, 30; href = "#Restricted-master", kind = "start"), # hide
    node("s", "Subgradient warm start\n(optional)", 300, 115; href = "#Subgradient-warm-start-(optional)"), # hide
    node("p0", "Phase 0\ncosts + penalised artificials", 300, 200; href = "#Phase-0"), # hide
    node("p1", "Phase 1\nfeasibility only", 90, 300; href = "#Phase-1"), # hide
    node("p2", "Phase 2\noriginal costs", 510, 320; href = "#Phase-2"), # hide
    node("r", "Result and status", 300, 520; href = "#Result-and-status", kind = "end"), # hide
], [ # hide
    edge("m", "s"), edge("s", "p0"), # hide
    edge("p0", "p1", "A"), edge("p0", "p2", "limit, !A"), edge("p0", "r", "C & !A"), # hide
    edge("p1", "p2", "!A"), edge("p1", "r", "C & A: infeasible"), # hide
    edge("p2", "r", "C or limit"), # hide
], height = 560) # hide
```

Two conditions decide where a phase goes next:

- (A): an artificial variable is positive in the master LP solution
- (C): the phase converged: no column with a negative reduced cost, or
  ``z_{MLP} = z_{DB}``

Inside each phase, every box above runs the iteration described in
[One iteration](@ref), until one of its stop conditions holds.

## Restricted master

The restricted master is the master problem over the columns generated so
far. At the start of a first run it has none: only the pure master variables
``y`` and the rows of the linking and convexity constraints. It is what you
see as `master_model(decomposition)` — a model of the same solver as your
JuMP model, with one variable per column.

Why start empty: any column could be wrong for the duals of the next
iteration, and the phases below make even an empty master feasible.

**Returns**: the columns that later runs start from. A second run on the
same workspace, as in each node of the tree, starts from all of them.

## Subgradient warm start (optional)

Off by default. When `subgradient_iterations` in [`ColGenConfig`](@ref) is
positive, the first run of a workspace starts by moving the duals ``\pi``
along subgradients of the dual bound instead of solving the master LP. The
columns priced on the way enter the master. The method, its stop conditions
and when it pays are on [Subgradient warm start](@ref).

**Hands to Phase 0**: the columns it generated. It stops the run instead
when a subproblem is infeasible or the bound reaches the incumbent.

## Phase 0

Phase 0 solves the master with the original costs plus an **artificial
variable** on each linking and convexity constraint, priced at a large cost
(10 000 per unit). The artificial variables make the restricted master
feasible from the first iteration, with no column at all; their cost pushes
them out as soon as real columns can do the job.

**Stops** when, after an iteration:

- no column has a negative reduced cost
- ``z_{MLP}`` and the iteration's dual bound ``z_{DB}`` are within
  ``10^{-6}``
- the iteration count exceeds `max_cg_iterations`
- the dual bound reaches the incumbent value: the node can be pruned (only
  inside branch-and-price)
- the time limit of the run is reached, `time_limit` in
  [`ColGenConfig`](@ref)

**Hands on**: if an artificial variable is still positive (A), the master may
be infeasible, and Phase 1 decides. If none is and the phase converged (C),
the run is over. Otherwise (a limit hit), Phase 2.

## Phase 1

Phase 1 answers one question: can the columns satisfy the master
constraints without artificial variables? It sets the cost of every column
and pure master variable to zero and the cost of every artificial variable
to one, so the master LP minimises the total infeasibility.

**Stops** when no column has a negative reduced cost, when
``z_{MLP} = z_{DB}``, or at the time limit. It has no iteration limit: a
verdict on feasibility must be a proof.

**Hands on**: no artificial variable left, Phase 2; artificial variables
left after convergence, the master is infeasible and the run ends with
status `master_infeasible`.

```@example cg
data = VertigoDoc.small_gap()
tight = (; data.cost, data.weight, capacity = [3, 3])   # far too small
model = VertigoDoc.gap_model(tight)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
result = run_col_gen(decomposition, ColGenConfig(silent = true))
@assert result.status == master_infeasible # hide
result.status
```

## Phase 2

Phase 2 removes the artificial variables and optimises the original costs.
It is reached after Phase 1 proved the master feasible, or after Phase 0 hit
a limit. Its stop conditions are those of Phase 0.

## One iteration

Every phase repeats the same iteration. It solves the master LP, prices
every subproblem at the master's duals, and adds the columns that improve
the master.

```@example cg
flowchart([ # hide
    node("lp", "Solve the master LP", 300, 30; href = "#Solve-the-master-LP"), # hide
    node("rc", "Reduced costs", 300, 110; href = "#Reduced-costs"), # hide
    node("sm", "Smooth the duals\n(if smoothing)", 300, 190; href = "#Smooth-the-duals"), # hide
    node("pr", "Price every subproblem", 300, 270; href = "#Price-every-subproblem"), # hide
    node("mp", "Misprice?", 300, 360; kind = "decision", width = 120, href = "#Smooth-the-duals"), # hide
    node("in", "Insert the columns", 300, 450; href = "#Insert-the-columns"), # hide
    node("db", "Dual bound and stop test", 300, 530; href = "#Dual-bound-and-stop-test"), # hide
], [ # hide
    edge("lp", "rc"), edge("rc", "sm"), edge("sm", "pr"), edge("pr", "mp"), # hide
    edge("mp", "in", "no"), edge("in", "db"), # hide
    edge("mp", "sm", "yes: less smoothing"; back = true, bend = -260), # hide
    edge("db", "lp", "no stop condition"; back = true, bend = 230), # hide
], height = 600) # hide
```

### Solve the master LP

The restricted master is solved as an LP. Its value is ``z_{MLP}``, an upper
bound on the master LP over all columns (in minimisation), and its duals are
``\pi`` and ``\nu^k``. An infeasible master LP ends the iteration; if the LP
solution happens to be integral, it becomes the incumbent of the run.

### Reduced costs

Each subproblem variable gets its reduced cost ``c^k - \pi^\top A^k``, the
cost the pricing problem optimises. Why the duals: a column improves the
master exactly when its cost is below what the master pays for the
constraints it covers.

### Smooth the duals

Off by default. With `smoothing_alpha` in [`ColGenConfig`](@ref) positive,
the subproblems are priced at a point between the best duals found so far
and the new ones, which stops the duals from swinging and saves iterations.
When that point yields no improving column at the true duals — a
**misprice** — the smoothing is reduced and the pricing runs again, at most
`max_misprice_iterations` times. See [Dual smoothing](@ref).

### Price every subproblem

Each subproblem solves ``\min_{x \in X^k} (c^k - \pi^\top A^k)\, x``, by
default with the solver of your JuMP model. Each returns its best solution,
which becomes a candidate column, and its optimal value, which feeds the
dual bound. A subproblem can be priced by your own algorithm instead of a
solver, with `set_pricer!`: see the tutorial
[Pricing with your own algorithm](../generated/05_custom_pricer.md).

An infeasible subproblem ends the run with status `subproblem_infeasible`:
no column of that block exists, whatever the duals.

### Insert the columns

A candidate enters the master when its reduced cost ``\bar c^k(x)`` is below
``-10^{-6}`` (above in maximisation), and only if the master does not
already hold the same column. Why the threshold: a column whose reduced cost
is numerically zero would not move the LP and could cycle.

### Dual bound and stop test

The subproblem values give the bound ``z_{DB}(\pi)`` of the
[home page](@ref "The problem it solves"). It holds for every iteration,
not only the last one, so the run keeps the best one found. The phase then
checks its stop conditions.

## Result and status

A run returns a `ColGenOutput` holding the status, ``z_{MLP}``
(`master_lp_obj`), the best dual bound (`incumbent_dual_bound`) and the
integer solution met on the way, if any (`ip_incumbent`).

| Status | Meaning |
|:---|:---|
| `optimal` | the master LP is solved over all columns: ``z_{MLP} = z_{DB}`` |
| `master_infeasible` | no combination of columns satisfies the master constraints |
| `subproblem_infeasible` | a subproblem has no solution |
| `iteration_limit` | `max_cg_iterations` reached; the bound is valid but not tight |
| `time_limit` | the time limit reached; same |
| `ip_pruned` | the bound reached the incumbent of the search tree |

A limit leaves a valid but weak bound. Here, five iterations are far from
enough, and the bound is still negative:

```@example cg
model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
result = run_col_gen(decomposition, ColGenConfig(silent = true, max_cg_iterations = 5))
@assert result.status == iteration_limit # hide
(result.status, result.master_lp_obj, result.incumbent_dual_bound)
```

Without the limit, the same model converges with ``z_{MLP} = z_{DB} = 63``:

```@example cg
model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
result = run_col_gen(decomposition, ColGenConfig(silent = true))
@assert result.status == optimal # hide
@assert result.incumbent_dual_bound ≈ 63 # hide
(result.status, result.master_lp_obj, result.incumbent_dual_bound)
```

!!! details "The model (`VertigoDoc.gap_model`)"
    ```@example
    using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "..", "models", "gap_model.jl"), String))) # hide
    ```

## The log

Unless `silent = true`, `run_col_gen` prints one line per iteration:

| Column | Meaning |
|:---|:---|
| `it` | iteration |
| `et` | elapsed time, in seconds |
| `cols` | columns added in the iteration |
| `al` | current smoothing coefficient ``\alpha`` (0 without smoothing) |
| `DB*` | best dual bound ``z_{DB}`` so far |
| `mlp` | master LP value ``z_{MLP}`` |
| `PB` | best integer solution met, if any |

In the first iterations ``z_{MLP}`` is large because the artificial
variables are still in the solution.

## Settings

All in [`ColGenConfig`](@ref); see [Options](@ref).

| Setting | Step it controls |
|:---|:---|
| `max_cg_iterations` | stop condition of Phases 0 and 2 |
| `time_limit` | stop condition of every phase |
| `smoothing_alpha` | [Smooth the duals](@ref) |
| `max_misprice_iterations` | [Smooth the duals](@ref) |
| `subgradient_iterations` | [Subgradient warm start (optional)](@ref) |
| `silent` | [The log](@ref) |

## Limits

- The artificial variables cost 10 000 per unit in Phase 0, and this cannot
  be changed. On a model whose costs are of that order, Phase 0 may end with
  artificial variables that Phase 1 then removes; the result is still
  correct, at the price of more iterations.
- The result gives the value of the master's integer solution, not the
  values of your variables: no public function maps a column solution back
  to them.
!!! warning "One decomposition, one run"
    A branch-and-price started on a decomposition that
    `run_col_gen` already solved returns a wrong optimum (0 instead
    of 63 on the model above). Build the decomposition again for each run.
    See [issue #181](https://github.com/nablarise/Vertigo.jl/issues/181).
