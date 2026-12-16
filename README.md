# Vertigo.jl

A Julia framework for branch-cut-and-price.

## Features

- **Declarative Dantzig-Wolfe decomposition** via the `@dantzig_wolfe` macro: pattern-based assignment of variables and constraints to master/subproblems
- **Column generation**
- **Custom pricing**: solve a subproblem with your own algorithm (`set_pricer!`)
- **Branch-and-price**
- **Tree search** with multiple strategies
- **Robust cut separation** with user-defined cut callbacks
- **Restricted master IP heuristic** for finding integer-feasible solutions
- **External solutions**: start from a known solution (`initial_solution`), or return one during the search (`primal_heuristic`)

Built on [MathOptInterface](https://github.com/jump-dev/MathOptInterface.jl) and [JuMP](https://github.com/jump-dev/JuMP.jl).

## Example

Generalized Assignment Problem solved with column generation via `@dantzig_wolfe`:

```julia
using JuMP, HiGHS, Vertigo

# Instance data
cost    = [5.0 8.0 14.0 20.0 5.0 4.0 13.0;
           18.0 14.0 15.0 16.0 3.0 8.0 19.0]
weight  = [1.0 1.0 1.0 5.0 2.0 1.0 4.0;
           5.0 3.0 4.0 1.0 4.0 1.0 1.0]
capacity = [11.0, 14.0]
K = 1:2; T = 1:7

# Build JuMP model
model = Model(HiGHS.Optimizer)
set_silent(model)
@variable(model, x[k in K, t in T], Bin)
@constraint(model, assign[t in T], sum(x[k, t] for k in K) == 1)
@constraint(model, knapsack[k in K], sum(weight[k, t] * x[k, t] for t in T) <= capacity[k])
@objective(model, Min, sum(cost[k, t] * x[k, t] for k in K, t in T))

# Decompose: x and knapsack per machine, assign stays in master
decomp, sp_map = @dantzig_wolfe model begin
    x[k, _]      => subproblem(k)
    assign[_]     => master()
    knapsack[k]   => subproblem(k)
end

# Solve via column generation
config = ColGenConfig()
workspace = ColGenWorkspace(decomp, config)
ctx = ColGenLoggerWorkspace(workspace)
output = run_column_generation(ctx)

println("Status: ", output.status)           # optimal
println("Dual bound: ", output.incumbent_dual_bound)  # 63.0
```

## Status

Experimental.
