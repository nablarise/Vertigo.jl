```@meta
CurrentModule = Vertigo
```

# Options

Every setting a user can change lives in one of two objects, both built with
keyword arguments; a setting you do not pass keeps its default. A column
generation run takes a [`ColGenConfig`](@ref); a branch-cut-and-price run
takes a [`BranchCutPriceConfig`](@ref), which holds a `ColGenConfig` for
the column generation of every node in its `colgen` field. There are no
presets.

On the two-machine instance of the [Quickstart](@ref):

```@example options
using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "VertigoDoc.jl")) # hide
function decompose()
    model = VertigoDoc.gap_model(VertigoDoc.small_gap())
    decomposition, _ = @dantzig_wolfe model begin
        x[k, _] => subproblem(k)
        assign[_] => master()
        knapsack[k] => subproblem(k)
    end
    return decomposition
end

colgen = ColGenConfig(smoothing_alpha = 0.5, silent = true)
bound = run_col_gen(decompose(), colgen).incumbent_dual_bound

config = BranchCutPriceConfig(colgen = colgen, node_limit = 100, log_level = 0)
result = run_branch_and_price(BranchCutPriceWorkspace(decompose(), config))
@assert result.incumbent.obj_value ≈ 63 # hide
(bound, result.incumbent.obj_value)
```

Each run gets its own decomposition: a second workspace on the same one
throws an `ArgumentError`, and so does a second `run_branch_and_price` on the
same workspace.

!!! details "The model (`VertigoDoc.gap_model`)"
    ```@example
    using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "models", "gap_model.jl"), String))) # hide
    ```

## Column generation settings

| Settings | Algorithm step they control |
|:---|:---|
| `max_cg_iterations`, `time_limit` | stop conditions of the [phases](algorithms/column_generation.md#Phase-0) |
| `smoothing_alpha`, `max_misprice_iterations` | [Dual smoothing](@ref) |
| `subgradient_iterations` | [Subgradient warm start](@ref) |
| `silent` | [the iteration log](algorithms/column_generation.md#The-log) |

```@docs
ColGenConfig
```

## Branch-cut-and-price settings

| Settings | Algorithm step they control |
|:---|:---|
| `colgen`, `cg_log_level` | [the column generation of each node](algorithms/branch_cut_price.md#Evaluate-the-node) |
| `strategy`, `node_limit`, `time_limit` | [Select a node](@ref) |
| `tol` | [Close or keep the node](@ref) |
| `separator`, `max_cut_rounds`, `min_gap_improvement` | [Cut separation](@ref) |
| `branching_strategy` | [Branching](@ref) |
| `initial_solution`, `primal_heuristic`, `rmp_heuristic`, `rmp_time_limit` | [Primal heuristics](@ref) |
| `log_level`, `dot_file` | [The search log](@ref), [the tree file](algorithms/branch_cut_price.md#Example:-the-search-tree) |

The two time limits combine: the one of `colgen` bounds each column
generation run (each node, each cut round), the one of the search bounds the
whole search, and a column generation run stops at whichever comes first.

```@docs
BranchCutPriceConfig
```
