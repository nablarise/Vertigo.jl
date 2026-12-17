# # Variables outside the blocks: outsourcing tasks
#
# Some variables belong to no block: a slack that lets a linking constraint
# be violated at a price, a count over all machines. Annotated
# `master()`, they stay in the master as ordinary LP variables, next to the
# columns. This tutorial assumes the [second one](02_branch_and_price.md).
#
# ## The problem
#
# Today only the first three machines of instance a10100 are available, and
# they cannot take the 100 tasks. A task can be outsourced instead, at a
# cost of 100. With ``u_t = 1`` when task ``t`` is outsourced:
#
# ```math
# \begin{aligned}
# \min\ & \sum_{k, t} c_{kt}\, x_{kt} + 100 \sum_t u_t \\
# \text{s.t.}\ & \sum_k x_{kt} + u_t = 1 && \text{for each task } t \\
# & \sum_t w_{kt}\, x_{kt} \le Q_k && \text{for each machine } k \\
# & x, u \text{ binary}
# \end{aligned}
# ```
#
# The variables ``u`` appear in the assignment constraints only, which are
# in the master: they are *pure master variables*, the ``y`` of the
# [notation](../index.md#The-problem-it-solves).

using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "..", "VertigoDoc.jl")) #hide
a10100 = VertigoDoc.a10100()
available = 1:3
data = (cost = a10100.cost[available, :], weight = a10100.weight[available, :],
    capacity = a10100.capacity[available])
nothing #hide

# !!! details "The model (`VertigoDoc.gap_model`)"
#     ```@example
#     using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "..", "models", "gap_model.jl"), String))) # hide
#     ```
#
# ## Without outsourcing
#
# The plain model, decomposed as before:

model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
plain = run_col_gen(decomposition, ColGenConfig(silent = true))
@assert plain.status == master_infeasible #hide
plain.status

# Three machines cannot hold the tasks: column generation proves the master
# infeasible, and there is nothing to optimise.
#
# ## Adding the outsourcing variables
#
# The variables ``u_t`` go into the model, into each assignment constraint,
# and into the objective:

penalty = 100.0

function outsourcing_model(data)
    model = VertigoDoc.gap_model(data)
    tasks = axes(data.cost, 2)
    @variable(model, u[t in tasks], Bin)
    for t in tasks
        set_normalized_coefficient(model[:assign][t], u[t], 1.0)
    end
    set_objective_coefficient.(model, u, penalty)
    return model
end
nothing #hide

# In the decomposition, `u[_] => master()` keeps every ``u_t`` in the master:

model = outsourcing_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    u[_] => master()
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
result = run_branch_and_price(BranchCutPriceWorkspace(decomposition, BranchCutPriceConfig()))
@assert result.status == Vertigo.OPTIMAL #hide
@assert result.incumbent.obj_value ≈ 4689 #hide
(result.status, result.incumbent.obj_value)

# The search proves an optimum of 4689, outsourcing included. Why it works:
# in the master LP, ``u_t`` is one more variable of the assignment row of
# task ``t``. Its dual ``\pi_t`` is now capped by the penalty — a task is
# never worth more than outsourcing it — and the pricing problems see that
# cap through their reduced costs. Branching treats ``u_t`` like any other
# integer variable.
#
# ## What changed
#
# A model that was infeasible with three machines becomes solvable, at a
# cost of 4689, by letting the master pay for the tasks the machines cannot
# take.
#
# Limits: a pure master variable may appear only in master constraints. The
# [subgradient warm start](@ref "Subgradient warm start") needs finite
# bounds on all of them; binaries are fine. As for the other variables, the
# result does not say which tasks were outsourced: no public function maps
# the incumbent back to `u` yet.
#
# Next, [pricing with your own algorithm](05_custom_pricer.md).
