# # Proving the integer optimum with branch-and-price
#
# Column generation gives a bound, and an integer solution only when the
# master LP happens to be integral. Branch-and-price searches a tree whose
# every node runs column generation, until an integer solution matches the
# bound. This tutorial assumes the
# [first one](01_column_generation.md).
#
# ## The problem
#
# The same generalized assignment problem, on a real benchmark instance:
# a10100 from the OR-Library class A, 10 machines and 100 tasks. The file has
# the same format as before; it is long, so it is linked rather than shown:
# `test/data/gap/gap_a.zip` in the repository, entry `a10100`.

using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "..", "VertigoDoc.jl")) #hide
data = VertigoDoc.a10100()
size(data.cost)

# !!! details "The model (`VertigoDoc.gap_model`)"
#     ```@example
#     using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "..", "models", "gap_model.jl"), String))) # hide
#     ```
#
# The decomposition is the one of the first tutorial: one subproblem per
# machine. A function builds it, since each run needs its own.

function decompose(data)
    model = VertigoDoc.gap_model(data)
    decomposition, _ = @dantzig_wolfe model begin
        x[k, _] => subproblem(k)
        assign[_] => master()
        knapsack[k] => subproblem(k)
    end
    return decomposition
end
nothing #hide

# ## The gap column generation leaves
#
# Column generation alone:

cg = run_col_gen(decompose(data), ColGenConfig(silent = true))
@assert cg.status == optimal #hide
@assert isapprox(cg.incumbent_dual_bound, 1360; atol = 1e-4) #hide
(cg.status, cg.incumbent_dual_bound, cg.ip_incumbent)

# The bound is 1360, but no master LP solution along the way was integral:
# there is no integer solution, so nothing proves that 1360 can be reached.
#
# ## Branch-and-price
#
# A `BranchCutPriceWorkspace` takes the
# decomposition and a [`BranchCutPriceConfig`](@ref); `log_level = 1` prints
# one line per node:

config = BranchCutPriceConfig(log_level = 1)
result = run_branch_and_price(BranchCutPriceWorkspace(decompose(data), config))
@assert result.status == Vertigo.OPTIMAL #hide
@assert result.incumbent.obj_value ≈ 1360 #hide
nothing #hide

# Each node runs column generation with the columns of the nodes before it,
# then, if it cannot be closed, tries to build an integer solution from its
# columns and branches on a fractional variable `x[k, t]`. The number of
# nodes varies from one run to the next.
#
# The result:

(result.status, result.incumbent.obj_value, result.best_dual_bound)

# `OPTIMAL`: an integer solution of value 1360 exists, and the bound proves
# that none is better. The status values are not exported, hence
# `Vertigo.OPTIMAL`. The other fields are the number of nodes evaluated and
# the master LP value at the root:

(result.nodes_explored, result.root_lp_value)

# ## Reading the assignment
#
# The result holds the optimal value, not the machine of each task. To read
# it, solve through the JuMP model: [`Vertigo.Optimizer`](@ref) takes the
# decomposition, the solver of the master and the subproblems, and the same
# configuration. `set_optimizer` then makes it the optimizer of the model, in
# place of HiGHS.

model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
optimizer = Vertigo.Optimizer(decomposition, HiGHS.Optimizer, BranchCutPriceConfig())
set_optimizer(model, optimizer)
optimize!(model)
@assert termination_status(model) == MOI.OPTIMAL #hide
@assert objective_value(model) ≈ 1360 #hide
(termination_status(model), objective_value(model))

# `value` then works as with any solver. The number of tasks of each machine:

x = model[:x]
@assert sum(value.(x)) ≈ 100 #hide
[round(Int, sum(value.(x[k, :]))) for k in axes(x, 1)]

# The model is solved as it was when decomposed: after a change, decompose it
# again.
#
# ## Stopping early
#
# On a hard instance you may want an answer within limits. With a node limit,
# the search stops with status `NODE_LIMIT`, the best solution found (if
# any) and a valid bound. The heuristic that builds integer solutions from
# the columns is turned off here, to show the search without it:

config = BranchCutPriceConfig(node_limit = 2, rmp_heuristic = false)
early = run_branch_and_price(BranchCutPriceWorkspace(decompose(data), config))
@assert early.status in (Vertigo.NODE_LIMIT, Vertigo.OPTIMAL) #hide
(early.status, early.best_dual_bound, early.incumbent)

# `time_limit` works the same way, in seconds. The other settings of the
# search — which node to explore next, how to branch — are on
# [Branch-cut-and-price](@ref).
#
# ## What you have, and what is next
#
# Column generation gave the bound 1360 with no integer solution;
# branch-and-price found a solution of 1360 and proved it optimal.
#
# Next, [identical machines](03_identical_machines.md): when several blocks
# are copies of each other, there is no need to price them one by one.
