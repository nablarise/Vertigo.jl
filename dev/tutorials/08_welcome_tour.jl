# # A tour of the advanced features
#
# The earlier tutorials each added one feature. This one applies several at
# once to instance a10100 and measures what each changes. The features:
#
# - a dedicated pricing algorithm, `KnapsackPricer`
#   ([Pricing with your own algorithm](05_custom_pricer.md))
# - a subgradient warm start, `subgradient_iterations`
#   ([Subgradient warm start](@ref))
# - dual smoothing, `smoothing_alpha` ([Dual smoothing](@ref))
# - a known solution, `initial_solution`
#   ([Starting from known solutions](07_external_solutions.md))
# - best-bound-first node selection, `strategy`
#   ([Branch-cut-and-price](@ref))
#
# Each is tried alone on top of the defaults, then all together except the
# known solution, which fails with `KnapsackPricer`
# ([see the warning](../algorithms/primal_heuristics.md#Limits)).

using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "..", "VertigoDoc.jl")) #hide
data = VertigoDoc.a10100()
machines = axes(data.cost, 1)
tasks = axes(data.cost, 2)
nothing #hide

# !!! details "The model (`VertigoDoc.gap_model`)"
#     ```@example
#     using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "..", "models", "gap_model.jl"), String))) # hide
#     ```
#
# The known solution is the greedy one of the
# [external solutions tutorial](07_external_solutions.md), of cost 1389:

function greedy(data)
    load = zeros(Int, length(machines))
    machine_of = Dict{Int,Int}()
    for t in sortperm([minimum(data.cost[:, t]) for t in tasks])
        for k in sortperm(data.cost[:, t])
            if load[k] + data.weight[k, t] <= data.capacity[k]
                load[k] += data.weight[k, t]
                machine_of[t] = k
                break
            end
        end
    end
    return machine_of
end
machine_of = greedy(data)
nothing #hide

# One function runs a branch-and-price with a given set of features, on a
# fresh decomposition, and returns the quantities to compare:

function solve(; knapsack_pricer = false, known = false, colgen = ColGenConfig(silent = true), kwargs...)
    model = VertigoDoc.gap_model(data)
    decomposition, _ = @dantzig_wolfe model begin
        x[k, _] => subproblem(k)
        assign[_] => master()
        knapsack[k] => subproblem(k)
    end
    if knapsack_pricer
        for id in subproblem_ids(decomposition)
            set_pricer!(decomposition, id, KnapsackPricer(decomposition, id))
        end
    end
    x = model[:x]
    initial_solution = known ? Dict(x[k, t] => 1.0 for (t, k) in machine_of) : nothing
    config = BranchCutPriceConfig(; colgen, initial_solution, kwargs...)
    timed = @timed run_branch_and_price(BranchCutPriceWorkspace(decomposition, config))
    result = timed.value
    return (status = result.status, optimum = result.incumbent.obj_value,
        root_bound = result.root_lp_value, nodes = result.nodes_explored,
        seconds = round(timed.time; digits = 1))
end
nothing #hide

# ## The runs

best_first = Vertigo.TreeSearch.DualBoundBestFirstStrategy()
runs = [
    "defaults" => solve(),
    "KnapsackPricer" => solve(knapsack_pricer = true),
    "subgradient (50)" => solve(colgen = ColGenConfig(silent = true, subgradient_iterations = 50)),
    "smoothing (0.5)" => solve(colgen = ColGenConfig(silent = true, smoothing_alpha = 0.5)),
    "known solution" => solve(known = true),
    "best bound first" => solve(strategy = best_first),
    "all but the known solution" => solve(knapsack_pricer = true, strategy = best_first,
        colgen = ColGenConfig(silent = true, subgradient_iterations = 50, smoothing_alpha = 0.5)),
]
for (_, run) in runs #hide
    @assert run.status == Vertigo.OPTIMAL #hide
    @assert run.optimum ≈ 1360 #hide
    @assert isapprox(run.root_bound, 1360; atol = 1e-4) #hide
end #hide
nothing #hide

# ## The comparison
#
# Status, optimum and root bound are fixed by the mathematics and the same in
# every run. Nodes and seconds come from this build and are **indicative
# only**: they change from one run to the next, and the seconds include
# compiling the code the first time it runs.

using Markdown
rows = ["| Features | Status | Optimum | Root bound | Nodes (indicative) | Seconds (indicative) |",
    "|:---|:---|:---|:---|:---|:---|"]
for (name, run) in runs
    push!(rows, "| $name | $(run.status) | $(round(run.optimum; digits = 2)) | " *
        "$(round(run.root_bound; digits = 2)) | $(run.nodes) | $(run.seconds) |")
end
Markdown.parse(join(rows, "\n"))

# Every run proves the same optimum, 1360, from the same root bound: the
# features change how fast the search gets there, never where it ends.
# Pricing knapsacks with a dynamic program instead of a MIP solver and
# warming up the duals with a subgradient are the ones that act on the cost
# of each node; a known solution and the node order act on which nodes are
# explored.
#
# ## Settings without a tutorial of their own
#
# - `max_cg_iterations` and the two `time_limit`s bound the effort; see
#   [Options](@ref).
# - `rmp_heuristic` and `rmp_time_limit` control the heuristic that solves
#   the master with integer columns; see [Primal heuristics](@ref).
# - `dot_file` writes the search tree, drawn on
#   [Branch-cut-and-price](@ref).
# - `log_level` and `cg_log_level` control the logs.
#
# Strong branching exists but fails with HiGHS 1.29; see [Branching](@ref).
