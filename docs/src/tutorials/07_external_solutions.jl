# # Starting from known solutions
#
# A search can only discard a node by its bound once it holds an integer
# solution to compare with. You often know one before the search — from a
# greedy rule, from yesterday's plan — and you often know how to repair a
# fractional solution into an integer one. Vertigo takes both. This
# tutorial assumes the [second one](02_branch_and_price.md).
#
# ## The problem
#
# Instance a10100 again: 10 machines, 100 tasks.

using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "..", "VertigoDoc.jl")) #hide
data = VertigoDoc.a10100()
machines = axes(data.cost, 1)
tasks = axes(data.cost, 2)

function decompose(data)
    model = VertigoDoc.gap_model(data)
    decomposition, _ = @dantzig_wolfe model begin
        x[k, _] => subproblem(k)
        assign[_] => master()
        knapsack[k] => subproblem(k)
    end
    return model, decomposition
end
nothing #hide

# !!! details "The model (`VertigoDoc.gap_model`)"
#     ```@example
#     using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "..", "models", "gap_model.jl"), String))) # hide
#     ```
#
# ## The gap: a search with nothing to compare
#
# A short search, two nodes, without the heuristic that builds solutions
# from the columns:

_, decomposition = decompose(data)
short = BranchCutPriceConfig(node_limit = 2, rmp_heuristic = false)
result = run_branch_and_price(BranchCutPriceWorkspace(decomposition, short))
(result.status, result.best_dual_bound, result.incumbent)

# A bound, and in this run no integer solution: the search cannot say how
# far from optimal it is.
#
# ## A known solution
#
# A greedy rule: take the tasks by increasing cheapest cost, and put each on
# the cheapest machine that still has room. It returns the machine of each
# task:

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
@assert length(machine_of) == length(tasks) #hide
@assert sum(data.cost[k, t] for (t, k) in machine_of) == 1389 #hide
(length(machine_of), sum(data.cost[k, t] for (t, k) in machine_of))

# Every task placed, at a cost of 1389. Vertigo takes a solution as a
# dictionary from your variables to their values; the variables left out are
# 0. It computes the cost itself, and refuses a solution that breaks a
# constraint with an `ArgumentError` that names it.

model, decomposition = decompose(data)
x = model[:x]
known = Dict(x[k, t] => 1.0 for (t, k) in machine_of)
nothing #hide

# With a time limit of zero, the search stops at once, and the incumbent can
# only be the known solution:

config = BranchCutPriceConfig(initial_solution = known, time_limit = 0.0)
result = run_branch_and_price(BranchCutPriceWorkspace(decomposition, config))
@assert result.incumbent.obj_value ≈ 1389 #hide
(result.status, result.incumbent.obj_value)

# The same short search as before, now with the known solution:

model, decomposition = decompose(data)
x = model[:x]
known = Dict(x[k, t] => 1.0 for (t, k) in machine_of)
config = BranchCutPriceConfig(node_limit = 2, rmp_heuristic = false, initial_solution = known)
result = run_branch_and_price(BranchCutPriceWorkspace(decomposition, config))
@assert result.incumbent.obj_value <= 1389 + 1e-6 #hide
(result.status, result.best_dual_bound, result.incumbent.obj_value)

# The search now reports a solution and its gap to the bound.
#
# ## A heuristic at each node
#
# `primal_heuristic` is called at each node that is about to be branched,
# with the master LP solution as a dictionary from your variables to their
# values. This one rounds it: each task goes to the machine where its value
# is the largest, if there is room, else to the next one. It gives up, by
# returning `nothing`, if a task fits nowhere.

function round_master_solution(values, x)
    load = zeros(Int, length(machines))
    solution = Dict{VariableRef,Float64}()
    for t in tasks
        placed = false
        for k in sortperm([get(values, x[k, t], 0.0) for k in machines]; rev = true)
            if !placed && load[k] + data.weight[k, t] <= data.capacity[k]
                load[k] += data.weight[k, t]
                solution[x[k, t]] = 1.0
                placed = true
            end
        end
        if !placed
            return nothing
        end
    end
    return solution
end
nothing #hide

# On a hand-made point, the greedy solution itself, it returns the same
# assignment:

rounded = round_master_solution(known, x)
@assert rounded == known #hide
rounded == known

# In the search, without the known solution:

model, decomposition = decompose(data)
x = model[:x]
config = BranchCutPriceConfig(
    node_limit = 2, rmp_heuristic = false,
    primal_heuristic = values -> round_master_solution(values, x),
)
result = run_branch_and_price(BranchCutPriceWorkspace(decomposition, config))
@assert !isnothing(result.incumbent) #hide
(result.status, result.best_dual_bound, result.incumbent.obj_value)

# Rounding the master solution of the first node already gives a solution.
# In the run above it is the optimum, 1360, and two nodes are enough to
# prove it; the number of nodes changes from one run to the next.
#
# ## The full search
#
# Both together, without a node limit:

model, decomposition = decompose(data)
x = model[:x]
known = Dict(x[k, t] => 1.0 for (t, k) in machine_of)
config = BranchCutPriceConfig(
    initial_solution = known,
    primal_heuristic = values -> round_master_solution(values, x),
)
result = run_branch_and_price(BranchCutPriceWorkspace(decomposition, config))
@assert result.status == Vertigo.OPTIMAL #hide
@assert result.incumbent.obj_value ≈ 1360 #hide
(result.status, result.incumbent.obj_value)

# ## What changed
#
# The two-node search went from a bound with no solution to a solution with
# a known gap, with either the greedy solution (1389) or the rounding
# heuristic; the full search proves the optimum, 1360.
#
# Limits: the heuristic receives the master solution in your variables, not
# the columns. With [identical](03_identical_machines.md) blocks, a solution
# is a vector of dictionaries, one per copy used. The restricted master
# heuristic (`rmp_heuristic`, on by default) is another source of solutions;
# see [Primal heuristics](@ref). A known solution or a heuristic cannot be
# combined with a pricer set by `set_pricer!` yet: see the warning there.
#
# Next, [a tour of the advanced features](08_welcome_tour.md).
