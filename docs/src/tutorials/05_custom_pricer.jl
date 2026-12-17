# # Pricing with your own algorithm
#
# By default each pricing problem is solved by the solver of your JuMP
# model, as a general integer program. When a subproblem has a structure a
# dedicated algorithm exploits, you can price it with that algorithm
# instead and keep everything else. This tutorial assumes the
# [first one](01_column_generation.md).
#
# ## Why
#
# In the generalized assignment problem, each machine's pricing problem is a
# 0-1 knapsack: with the reduced costs ``\bar c_t`` of the tasks, keep the
# tasks that pay the most within the capacity,
#
# ```math
# \min_{z \in \{0,1\}^n} \ \sum_t \bar c_t\, z_t
# \quad \text{s.t.} \quad \sum_t w_t\, z_t \le Q .
# ```
#
# A dynamic program over the capacity solves it exactly in ``O(nQ)``, with
# no solver call. Column generation solves thousands of these.
#
# ## The contract
#
# A pricing function receives one argument, an `OracleQuery`, with
#
# - `costs`: the reduced cost of each variable of the subproblem, in an
#   order you choose;
# - `sense`: whether to minimise or maximise.
#
# It returns an `OracleAnswer(solutions, bound)`: some solutions, each a
# vector of variable values in the same order, and a bound on
# ``\sum_t \bar c_t z_t`` valid for every solution of the subproblem — its
# optimal value, when the function solves it exactly. The costs hold no
# convexity dual: Vertigo adds it.
#
# The function replaces the whole subproblem: the constraints of the
# subproblem model are no longer checked, so the function must enforce
# them.
#
# ## The data and the model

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
# ## The knapsack, on its own
#
# The dynamic program: `best[c]` is the best gain with capacity `c`, and
# `taken[t, c]` records whether task `t` is in it. Only tasks with a negative
# reduced cost are worth taking.

function solve_machine(k, costs)
    capacity = data.capacity[k]
    weight = data.weight[k, :]
    best = zeros(capacity + 1)
    taken = falses(length(costs), capacity + 1)
    for t in eachindex(costs)
        gain = -costs[t]
        if gain > 0
            for c in capacity:-1:weight[t]
                if best[c - weight[t] + 1] + gain > best[c + 1]
                    best[c + 1] = best[c - weight[t] + 1] + gain
                    taken[t, c + 1] = true
                end
            end
        end
    end
    values = zeros(length(costs))
    c = capacity
    for t in reverse(eachindex(costs))
        if taken[t, c + 1]
            values[t] = 1.0
            c -= weight[t]
        end
    end
    return values, sum(costs .* values)
end
nothing #hide

# Before plugging it in, call it on hand-made costs: if every task had a
# reduced cost of -1, machine 1 would take as many tasks as fit:

values, value = solve_machine(1, fill(-1.0, length(tasks)))
@assert value ≈ -sum(values) #hide
@assert sum(data.weight[1, t] * values[t] for t in tasks) <= data.capacity[1] #hide
(sum(values), value)

# ## Plugging it in
#
# `set_pricer!` takes the
# function, the decomposition, and the variables of one subproblem, in the
# order of the costs. Here, machine `k`'s tasks in order:

model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
x = model[:x]
for k in machines
    set_pricer!(decomposition, [x[k, t] for t in tasks]) do query
        values, value = solve_machine(k, query.costs)
        return OracleAnswer([values], value)
    end
end
own = @timed run_col_gen(decomposition, ColGenConfig(silent = true))
@assert isapprox(own.value.incumbent_dual_bound, 1360; atol = 1e-4) #hide
own.value.incumbent_dual_bound

# The same bound as with the solver, 1360. For comparison, the solver
# prices the same decomposition:

model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
solver = @timed run_col_gen(decomposition, ColGenConfig(silent = true))
@assert isapprox(solver.value.incumbent_dual_bound, 1360; atol = 1e-4) #hide
solver.value.incumbent_dual_bound

# ## The bundled knapsack pricer
#
# Knapsack subproblems are common enough that Vertigo ships a pricer for
# them, `KnapsackPricer`. It reads the weights and the capacity from the
# subproblem model, so it needs no function from you; it throws an
# `ArgumentError` if the subproblem is not a 0-1 knapsack with integer
# weights. It is set per subproblem identifier:

model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
for id in subproblem_ids(decomposition)
    set_pricer!(decomposition, id, KnapsackPricer(decomposition, id))
end
bundled = @timed run_col_gen(decomposition, ColGenConfig(silent = true))
@assert isapprox(bundled.value.incumbent_dual_bound, 1360; atol = 1e-4) #hide
bundled.value.incumbent_dual_bound

# ## What changed
#
# The three runs reach the same bound, 1360; only the time differs. The
# times below are those of this build, indicative only (they include
# compilation for the first call of each function):

[("solver", solver.time), ("your function", own.time), ("KnapsackPricer", bundled.time)]

# Limits: the pricing function must solve the whole subproblem — Vertigo
# does not check its solutions against the subproblem constraints. It may
# return heuristic solutions with the bound `-Inf`, meaning that no bound is
# known; it must never return no solution with the bound `-Inf`, which
# throws an `ArgumentError`. And the variables passed to `set_pricer!` must be those
# of the model that was decomposed: variables of another model throw an
# `ArgumentError` ("… is not a subproblem variable").
#
# !!! warning "Pricers and known solutions"
#     With a pricer set by `set_pricer!`, an `initial_solution` or a
#     `primal_heuristic` makes branch-and-price throw a `MethodError`
#     ([issue #182](https://github.com/nablarise/Vertigo.jl/issues/182)).
#
# Next, [cuts on the original variables](06_cuts.md).
