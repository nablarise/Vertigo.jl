<div align="center">

# Vertigo.jl

*Branch-cut-and-price for JuMP models*

[![Documentation](https://img.shields.io/badge/docs-dev-blue?style=flat-square)](https://guimarqu.github.io/Vertigo.jl/dev/)
[![Documentation build](https://img.shields.io/github/actions/workflow/status/guimarqu/Vertigo.jl/documentation.yml?branch=main&style=flat-square&label=docs%20build)](https://github.com/guimarqu/Vertigo.jl/actions/workflows/documentation.yml)
[![Julia](https://img.shields.io/badge/Julia-1.11+-9558B2?style=flat-square&logo=julia&logoColor=white)](https://julialang.org)
[![License](https://img.shields.io/badge/license-MIT-yellow?style=flat-square)](LICENSE.md)

[Features](#features) • [Installation](#installation) • [Quickstart](#quickstart) • [Going further](#going-further) • [Documentation](#documentation)

</div>

Vertigo solves mixed-integer programs that fall apart into independent blocks once a few linking constraints are set aside: assigning tasks to machines, packing items into bins, routing vehicles.

Write the model in [JuMP](https://github.com/jump-dev/JuMP.jl) as you would for any solver and say which constraints link the blocks. Vertigo applies a Dantzig–Wolfe decomposition, then uses column generation for the bound and branch-cut-and-price for the integer optimum.

> [!WARNING]
> Vertigo is experimental: its API may change without notice.

## Features

- **Declarative decomposition**: `@dantzig_wolfe` assigns the variables and constraints of a JuMP model to the master or to a subproblem, by name
- **Custom pricing**: use a MIP solver, the bundled knapsack algorithm, or your own function
- **Identical subproblems**: price interchangeable blocks only once
- **Faster convergence**: dual smoothing and a subgradient warm start
- **Robust cuts**: separate cuts on the original variables with a callback
- **Configurable search**: five node selection strategies, most-fractional or strong branching
- **Primal heuristics**: restricted master IP, your own heuristic, or a known starting solution

## Installation

Vertigo is not registered yet. Install it from its repository, along with JuMP and a solver:

```julia
using Pkg
Pkg.add(url = "https://github.com/nablarise/Vertigo.jl")
Pkg.add(["JuMP", "HiGHS"])
```

The examples use [HiGHS](https://highs.dev), which is open source. Any JuMP solver that returns LP duals and solves integer programs should also work.

## Quickstart

Assign seven tasks to two machines at minimum cost, without exceeding the capacity of either machine:

```julia
using JuMP, HiGHS, Vertigo

cost     = [5 8 14 20 5 4 13; 18 14 15 16 3 8 19]
weight   = [1 1 1 5 2 1 4; 5 3 4 1 4 1 1]
capacity = [11, 14]
machines, tasks = axes(cost)

# 1. Write an ordinary JuMP model
model = Model(HiGHS.Optimizer)
set_silent(model)
@variable(model, x[k in machines, t in tasks], Bin)
@constraint(model, assign[t in tasks], sum(x[k, t] for k in machines) == 1)
@constraint(model, knapsack[k in machines],
    sum(weight[k, t] * x[k, t] for t in tasks) <= capacity[k])
@objective(model, Min, sum(cost[k, t] * x[k, t] for k in machines, t in tasks))

# 2. Make each machine a subproblem; the assignment constraints link them
decomposition, _ = @dantzig_wolfe model begin
    x[k, _]     => subproblem(k)
    knapsack[k] => subproblem(k)
    assign[_]   => master()
end

# 3. Solve by branch-and-price
workspace = BranchCutPriceWorkspace(decomposition, BranchCutPriceConfig())
result = run_branch_and_price(workspace)

result.status               # OPTIMAL
result.incumbent.obj_value  # 63.0
result.best_dual_bound      # 63.0
```

If you only need the bound, replace step 3 with `run_col_gen(decomposition, ColGenConfig())`.

> [!NOTE]
> The result gives the value of the best solution, but there is no public function yet to map that solution back to the variables of your model.

## Going further

**Swap the pricer.** Each subproblem above is a 0-1 knapsack, so a dedicated algorithm can replace the MIP solver. Add this before step 3:

```julia
for id in subproblem_ids(decomposition)
    set_pricer!(decomposition, id, KnapsackPricer(decomposition, id))
end
```

**Tune the search.** All settings live in two configuration objects:

```julia
config = BranchCutPriceConfig(
    colgen = ColGenConfig(smoothing_alpha = 0.5),
    node_limit = 100,
    time_limit = 60.0,
)
```

> [!IMPORTANT]
> One decomposition, one workspace: build a new decomposition for each run. `run_col_gen` creates a workspace too, and a second workspace on the same decomposition throws an `ArgumentError`. So does a second `run_branch_and_price` on the same workspace.

## Documentation

| I want to... | Read |
|:---|:---|
| learn step by step | [Column generation](https://guimarqu.github.io/Vertigo.jl/dev/generated/01_column_generation/), then [branch-and-price](https://guimarqu.github.io/Vertigo.jl/dev/generated/02_branch_and_price/) |
| price with my own algorithm | [Custom pricer tutorial](https://guimarqu.github.io/Vertigo.jl/dev/generated/05_custom_pricer/) |
| strengthen the bound with cuts | [Cuts tutorial](https://guimarqu.github.io/Vertigo.jl/dev/generated/06_cuts/) |
| look up a setting | [Options](https://guimarqu.github.io/Vertigo.jl/dev/options/) |
| understand the algorithms | [Branch-cut-and-price](https://guimarqu.github.io/Vertigo.jl/dev/algorithms/branch_cut_price/) |
| work on Vertigo itself | [Concepts](https://guimarqu.github.io/Vertigo.jl/dev/developers/concepts/) and [recipes](https://guimarqu.github.io/Vertigo.jl/dev/developers/recipes/) |

Benchmarks on the generalized assignment problem are in [`examples/`](examples/README.md).
