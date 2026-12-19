```@meta
CurrentModule = Vertigo
```

# Quickstart

Two machines, seven tasks: every task goes to one machine, a machine's load
stays within its capacity, and the total cost is minimised. This is a
generalized assignment problem. The instance is a text file in the usual
OR-Library format: the number of machines and of tasks, the costs, the
weights, the capacities.

!!! details "small_gap.txt"
    ```@example
    using Markdown; Markdown.MD(Markdown.Code("text", read(joinpath(@__DIR__, "data", "small_gap.txt"), String))) # hide
    ```

The model, written in JuMP as for any solver: a binary ``x_{kt}`` says
that task ``t`` goes to machine ``k``.

```@example
using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "models", "gap_model.jl"), String))) # hide
```

The documentation keeps this function, and the reader of the instance, in a
small module of its own, `VertigoDoc`; in your code, the model is your own.

```@example quick
using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "VertigoDoc.jl")) # hide
data = VertigoDoc.small_gap()
model = VertigoDoc.gap_model(data)
nothing # hide
```

Each machine, with its variables and its capacity constraint, becomes a
subproblem; the assignment constraints stay in the master:

```@example quick
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
nothing # hide
```

Solve it by branch-and-price. [`Vertigo.Optimizer`](@ref) becomes the
optimizer of `model`, and HiGHS solves the master and the subproblems. The
search stops when the best integer solution matches the dual bound:

```@example quick
Vertigo.Optimizer(decomposition, HiGHS.Optimizer, BranchCutPriceConfig())
optimize!(model)
@assert termination_status(model) == MOI.OPTIMAL # hide
@assert objective_value(model) ≈ 63 # hide
(termination_status(model), objective_value(model), objective_bound(model))
```

The optimum costs 63, and the dual bound proves it.

The solution is read from the model, as with any solver. The tasks of each
machine:

```@example quick
x = model[:x]
@assert all(sum(value(x[k, t]) for k in axes(x, 1)) ≈ 1 for t in axes(x, 2)) # hide
[[t for t in axes(x, 2) if value(x[k, t]) > 0.5] for k in axes(x, 1)]
```

Next: the [first tutorial](generated/01_column_generation.md) explains
what happened, step by step.
