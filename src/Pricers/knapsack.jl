# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

# ────────────────────────────────────────────────────────────────────────────────────────
# KNAPSACK SOLVER
# ────────────────────────────────────────────────────────────────────────────────────────

# Margin on the comparison of float bounds, relative to the bound.
const KNAPSACK_BOUND_TOL = 1e-9

"""
    solve_knapsack(profits, weights, capacity) -> (profit, items)

Solve a 0-1 knapsack exactly and return its best profit with the items taken.
Weights are non-negative integers; profits are any real numbers.

Most items are settled by a bound: an item stays open only if changing the
choice made for it at the fractional optimum can still beat a greedy solution.
A dynamic program over the capacity decides the open ones.
"""
function solve_knapsack(profits, weights, capacity)
    items = Int[]
    candidates = Int[]
    for i in eachindex(profits)
        if profits[i] > 0 && weights[i] == 0
            push!(items, i)
        elseif profits[i] > 0 && weights[i] <= capacity
            push!(candidates, i)
        end
    end
    sort!(candidates; by = i -> profits[i] / weights[i], rev = true)

    room = _settle_items!(items, candidates, profits, weights, capacity)
    _fill_knapsack!(items, candidates, profits, weights, room)
    return sum(i -> profits[i], items; init = 0.0), items
end

# Move the items surely in an optimal solution from `open` to `items`, drop
# those surely out, and return the capacity left. `open` is sorted by density.
function _settle_items!(items, open, profits, weights, capacity)
    nb_dense = 0    # the densest items that fit together
    room = capacity
    while nb_dense < length(open) && weights[open[nb_dense + 1]] <= room
        nb_dense += 1
        room -= weights[open[nb_dense]]
    end
    if nb_dense == length(open)
        append!(items, open)
        empty!(open)
        return room
    end

    greedy = sum(i -> profits[i], view(open, 1:nb_dense); init = 0.0)
    for i in view(open, nb_dense+1:length(open))
        if weights[i] <= room
            room -= weights[i]
            greedy += profits[i]
        end
    end

    # Pricing the capacity at any price bounds the profit. Reversing the choice
    # of an item lowers that bound by its loss.
    split = open[nb_dense + 1]
    price = profits[split] / weights[split]
    loss(i) = abs(profits[i] - price * weights[i])
    bound = capacity * price + sum(i -> max(0.0, profits[i] - price * weights[i]), open)
    threshold = greedy - KNAPSACK_BOUND_TOL * bound

    left = capacity
    nb_open = 0
    for (rank, i) in enumerate(open)
        if bound - loss(i) >= threshold
            nb_open += 1
            open[nb_open] = i
        elseif rank <= nb_dense
            push!(items, i)
            left -= weights[i]
        end
    end
    resize!(open, nb_open)
    return left
end

# Add to `items` the best choice among `open`. Column `k + 1` of the table holds
# the best profit of the first `k` open items, by capacity.
function _fill_knapsack!(items, open, profits, weights, capacity)
    best = zeros(capacity + 1, length(open) + 1)
    @inbounds for (k, i) in enumerate(open)
        profit, weight = profits[i], weights[i]
        for c in 1:min(weight, capacity + 1)
            best[c, k+1] = best[c, k]
        end
        @simd for c in weight+1:capacity+1
            best[c, k+1] = max(best[c, k], best[c-weight, k] + profit)
        end
    end
    c = capacity + 1
    for k in length(open):-1:1
        if best[c, k+1] != best[c, k]
            push!(items, open[k])
            c -= weights[open[k]]
        end
    end
    return nothing
end

# ────────────────────────────────────────────────────────────────────────────────────────
# PRICER
# ────────────────────────────────────────────────────────────────────────────────────────

"""
    KnapsackPricer(decomp, sp_id)

Exact pricer of a subproblem that is a 0-1 knapsack, by dynamic programming.

The knapsack is read from the subproblem model: binary variables and one `≤`
row, with non-negative integer weights. Anything else throws an
`ArgumentError`. Put the pricer in the place of the model to use it:

```julia
for sp_id in subproblem_ids(decomp)
    sp_models(decomp)[sp_id] = KnapsackPricer(decomp, sp_id)
end
```
"""
struct KnapsackPricer
    variables::Vector{MOI.VariableIndex}
    position::Dict{MOI.VariableIndex,Int}    # of each variable in `variables`
    weights::Vector{Int}
    capacity::Int
    costs::Vector{Float64}                   # current reduced costs
    constant::Float64                        # of the subproblem objective
end

function KnapsackPricer(decomp, sp_id)
    model = sp_model(decomp, sp_id)
    variables = collect(subproblem_variables(decomp, sp_id))
    row = _knapsack_row(model, variables)
    if isnothing(row)
        throw(ArgumentError(
            "Subproblem $sp_id is not a 0-1 knapsack: it needs binary variables " *
            "and one ≤ row with non-negative integer weights."
        ))
    end
    weights, capacity = row
    objective = MOI.get(model, MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}())
    return KnapsackPricer(
        variables, Dict(var => i for (i, var) in enumerate(variables)),
        weights, capacity, zeros(length(variables)), objective.constant
    )
end

# The weights of `variables` and the capacity, or `nothing` if `model` is not a
# 0-1 knapsack on these variables.
function _knapsack_row(model, variables)
    Row = MOI.ScalarAffineFunction{Float64}
    types = Set(MOI.get(model, MOI.ListOfConstraintTypesPresent()))
    if types != Set([(MOI.VariableIndex, MOI.ZeroOne), (Row, MOI.LessThan{Float64})])
        return nothing
    end
    rows = MOI.get(model, MOI.ListOfConstraintIndices{Row,MOI.LessThan{Float64}}())
    nb_binaries = MOI.get(model, MOI.NumberOfConstraints{MOI.VariableIndex,MOI.ZeroOne}())
    nb_variables = MOI.get(model, MOI.NumberOfVariables())
    if length(rows) != 1 || !(nb_binaries == nb_variables == length(variables))
        return nothing
    end

    row = MOI.get(model, MOI.ConstraintFunction(), only(rows))
    weight = Dict(var => 0.0 for var in variables)
    for term in row.terms
        weight[term.variable] += term.coefficient
    end
    capacity = MOI.get(model, MOI.ConstraintSet(), only(rows)).upper - row.constant
    if capacity < 0 || !all(w -> w >= 0 && isinteger(w), values(weight))
        return nothing
    end
    weights = [Int(weight[var]) for var in variables]
    # A capacity above the total weight is no constraint: it only costs memory.
    return weights, floor(Int, min(capacity, sum(weights)))
end

function MOI.modify(
    pricer::KnapsackPricer, ::MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}},
    change::MOI.ScalarCoefficientChange{Float64}
)
    pricer.costs[pricer.position[change.variable]] = change.new_coefficient
    return nothing
end

function get_pricing_subprob_optimizer(::ExactStage, sp::PricingSubproblem{KnapsackPricer})
    return moi_pricing_sp(sp)
end

function optimize_pricing_problem!(
    ws::ColGenWorkspace, sp_id, ::PricingSubproblem{KnapsackPricer},
    pricer::KnapsackPricer, _mast_dual_sol, _stab_changes_mast_dual_sol
)
    sense = is_minimization(ws) ? -1.0 : 1.0
    profit, items = solve_knapsack(sense .* pricer.costs, pricer.weights, pricer.capacity)

    value = pricer.constant + sense * profit
    entries = [(pricer.variables[i], 1.0) for i in items]
    sol = PricingPrimalSolution(sp_id, _SpSolution(sp_id, value, entries))
    return PricingSolution(false, false, value, value, [sol])
end
