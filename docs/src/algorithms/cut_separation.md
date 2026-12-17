```@meta
CurrentModule = Vertigo
```

# Cut separation

The master LP bound can be weak when the decomposition loses a relation
between blocks: each machine is priced on its own, so nothing tells the
master that the open machines must, together, hold every task. A cut states
such a relation as an inequality on your original variables. Vertigo asks
your separator for cuts that the current master solution violates, adds
them to the master, and runs column generation again, which raises the
bound. This is the cut part of
[branch-cut-and-price](@ref "Branch-cut-and-price").

With the notation of the [home page](@ref "The problem it solves"): a cut is
an inequality on the original variables ``x`` and ``y``, never on the
columns ``\lambda``.

```@setup cuts
using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "..", "VertigoDoc.jl"))
opening_data = VertigoDoc.opening_costs_data()
include(joinpath(@__DIR__, "..", "views.jl"))
```

## Overview

```@example cuts
flowchart([ # hide
    node("cg", "Column generation at the node", 300, 30; kind = "start", href = "#Robust-cuts"), # hide
    node("pj", "Master solution in your variables", 300, 115; href = "#What-the-separator-receives"), # hide
    node("sp", "Your separator", 300, 200; href = "#What-the-separator-returns"), # hide
    node("ad", "Add the cuts to the master", 300, 285; href = "#Robust-cuts"), # hide
    node("t", "Keep going?", 300, 375; kind = "decision", width = 140, href = "#When-the-rounds-stop"), # hide
    node("out", "Node bound", 300, 460; kind = "end"), # hide
], [ # hide
    edge("cg", "pj"), edge("pj", "sp"), edge("sp", "ad"), edge("ad", "t"), # hide
    edge("t", "out", "otherwise"), # hide
    edge("t", "cg", "cuts added & LP moved"; back = true, bend = -260), # hide
], height = 520) # hide
```

## Robust cuts

A cut ``\alpha^\top x \ge \beta`` on the original variables becomes, in the
master, a row on the columns: column ``q`` of block ``k`` gets the
coefficient ``\alpha^\top x^k_q``. Its dual ``\mu \ge 0`` then enters the
reduced cost of every subproblem variable like the dual of any linking
constraint:

```math
\bar c^k(x) = (c^k - \pi^\top A^k - \mu\, \alpha^k)\, x - \nu^k
```

where ``\alpha^k`` is the part of ``\alpha`` on the variables of block
``k``. Why this matters: the pricing problems only see new costs, never new
constraints, so they keep their structure and a custom pricer still works.
Such cuts are called *robust*.

## What the separator receives

A dictionary from each original variable to its value in the current master
solution, recovered from the columns. With `@dantzig_wolfe`, the keys are
the `VariableRef`s of your JuMP model, so `values[y[k]]` reads the value of
`y[k]`. A variable at zero may be absent: read it with `get(values, v, 0.0)`.

## What the separator returns

A vector of cuts, each a `SeparatedCut`: a dictionary from your
variables to coefficients, and an `MOI.GreaterThan`, `MOI.LessThan` or
`MOI.EqualTo` set. An empty vector says that no cut is violated. Wrap the
function in a `CustomCutSeparator` and pass it as `separator` in
[`BranchCutPriceConfig`](@ref), with `max_cut_rounds` above zero: it is 0
by default, which turns separation off. The separator must return valid
inequalities: Vertigo does not check them.

## When the rounds stop

After each round, the node goes on with another round of column generation
and separation only if all of these hold:

- the round added at least one cut
- fewer than `max_cut_rounds` rounds have run
- column generation ended with status `optimal`
- the master LP value moved by at least `min_gap_improvement`, relatively
  (1% by default)

## Example: machines that must hold every task

Five machines must be opened, at a cost, before they take tasks; each task
weighs the same on every machine. The decomposition puts a machine, its
opening variable ``y_k`` and its tasks in one block:

```@example cuts
model = VertigoDoc.opening_costs_model(opening_data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    y[k] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
nothing # hide
```

!!! details "The model (`VertigoDoc.opening_costs_model`)"
    ```@example
    using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "..", "models", "opening_costs.jl"), String))) # hide
    ```

Any integer solution opens a set ``h`` of machines whose capacities add up
to the total weight ``W``. Let ``H`` be all such sets. For ``\psi \ge 0``
with ``\psi^\top h \ge 1`` for every ``h \in H``, the inequality
``\psi^\top y \ge 1`` is valid. Given the master's values ``\bar y``, the
most violated one solves

```math
\min_{\psi \ge 0} \ \psi^\top \bar y
\quad \text{s.t.} \quad \psi^\top h \ge 1, \quad h \in H
```

and is violated when the optimum is below 1. The separator enumerates ``H``
once and solves this LP at each call. It is built from the variables
``y`` of the model it separates for:

```@example cuts
machines = eachindex(opening_data.capacity)
total_weight = sum(opening_data.weight)
H = [h for h in Iterators.product(fill(0:1, length(machines))...)
     if sum(h .* opening_data.capacity) >= total_weight]

function capacity_separator(y)
    separation = Model(HiGHS.Optimizer)
    set_silent(separation)
    @variable(separation, ψ[machines] >= 0)
    @constraint(separation, [h in H], sum(ψ[k] * h[k] for k in machines) >= 1)
    return CustomCutSeparator() do values
        ȳ = [get(values, y[k], 0.0) for k in machines]
        @objective(separation, Min, sum(ȳ[k] * ψ[k] for k in machines))
        optimize!(separation)
        if objective_value(separation) >= 1 - 1e-6
            return SeparatedCut{VariableRef}[]
        end
        cut = Dict(y[k] => value(ψ[k]) for k in machines)
        return [SeparatedCut{VariableRef}(cut, MOI.GreaterThan(1.0))]
    end
end
nothing # hide
```

The root node alone (`node_limit = 1`), without and then with the separator:

```@example cuts
function root_bound(decomposition; kwargs...)
    config = BranchCutPriceConfig(; node_limit = 1, rmp_heuristic = false, kwargs...)
    return run_branch_and_price(BranchCutPriceWorkspace(decomposition, config)).root_lp_value
end
without = root_bound(decomposition)

model = VertigoDoc.opening_costs_model(opening_data)  # a fresh decomposition for the second run
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    y[k] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
separator = capacity_separator(model[:y])
with = root_bound(decomposition; separator, max_cut_rounds = 20, min_gap_improvement = 0.0)
@assert isapprox(without, 396.2954; atol = 1e-3) # hide
@assert isapprox(with, 440.395; atol = 1e-3) # hide
(without, with)
```

The cuts raise the root bound from about 396.3 to 440.4; the optimum is
440.55. The tutorial [Cuts on the original variables](../generated/06_cuts.md)
goes on to solve it, and shows what the tree costs without them.

## Settings

| Setting | Step |
|:---|:---|
| `separator` | [What the separator returns](@ref) |
| `max_cut_rounds`, `min_gap_improvement` | [When the rounds stop](@ref) |

All in [`BranchCutPriceConfig`](@ref); see [Options](@ref).

## Limits

- Only robust cuts: a cut is linear in the original variables. Cuts on the
  columns themselves (such as subset-row cuts) are not supported.
- Cuts are separated at every node; there is no setting to separate at the
  root only.
- The separator sees the master solution in your variables only: it cannot
  read the columns.
