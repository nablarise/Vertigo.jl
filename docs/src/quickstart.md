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

Solve it by branch-and-price. The search stops when the best integer
solution matches the dual bound:

```@example quick
workspace = BranchCutPriceWorkspace(decomposition, BranchCutPriceConfig())
result = run_branch_and_price(workspace)
@assert result.status == Vertigo.OPTIMAL # hide
@assert result.incumbent.obj_value ≈ 63 # hide
(result.status, result.incumbent.obj_value, result.best_dual_bound)
```

The optimum costs 63, and the dual bound proves it.

!!! note "Reading the solution"
    The result gives the value of the best solution, not the value of each
    variable `x[k, t]`: Vertigo has no public function yet that maps the
    incumbent back to the variables of your model.

Next: the [first tutorial](generated/01_column_generation.md) explains
what happened, step by step.
