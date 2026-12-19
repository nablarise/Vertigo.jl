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
that task ``t`` goes to machine ``k``. It has no solver yet.
`VertigoDoc.small_gap()`, a function of this documentation, reads the file.

```@example quick
using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "VertigoDoc.jl")) # hide
data = VertigoDoc.small_gap()
machines, tasks = axes(data.cost)

model = Model()
@variable(model, x[k in machines, t in tasks], Bin)
@constraint(model, assign[t in tasks], sum(x[k, t] for k in machines) == 1)
@constraint(model, knapsack[k in machines],
    sum(data.weight[k, t] * x[k, t] for t in tasks) <= data.capacity[k])
@objective(model, Min, sum(data.cost[k, t] * x[k, t] for k in machines, t in tasks))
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

Solve it by branch-and-price. [`Vertigo.Optimizer`](@ref) solves the
decomposition, with HiGHS for the master and the subproblems, and
`set_optimizer` gives it to the model. The search stops when the best integer
solution matches the dual bound:

```@example quick
optimizer = Vertigo.Optimizer(decomposition, HiGHS.Optimizer, BranchCutPriceConfig())
set_optimizer(model, optimizer)
optimize!(model)
@assert termination_status(model) == MOI.OPTIMAL # hide
@assert objective_value(model) ≈ 63 # hide
(termination_status(model), objective_value(model), objective_bound(model))
```

The optimum costs 63, and the dual bound proves it.

The solution is read from the model, as with any solver. The tasks of each
machine:

```@example quick
@assert all(sum(value(x[k, t]) for k in machines) ≈ 1 for t in tasks) # hide
[[t for t in tasks if value(x[k, t]) > 0.5] for k in machines]
```

Next: the [first tutorial](generated/01_column_generation.md) explains
what happened, step by step.
