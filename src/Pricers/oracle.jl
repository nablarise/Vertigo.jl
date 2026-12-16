# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

"""
    OracleQuery

What a pricing function set with [`set_pricer!`](@ref) receives.

Fields:
- `costs`: the reduced cost of each variable, in the order given to
  `set_pricer!`
- `sense`: `MOI.MIN_SENSE` or `MOI.MAX_SENSE`
"""
struct OracleQuery
    costs::Vector{Float64}
    sense::MOI.OptimizationSense
end

"""
    OracleAnswer(solutions, bound)

What a pricing function set with [`set_pricer!`](@ref) returns.

Fields:
- `solutions`: the solutions found, each a vector with the value of every
  variable, in the order of `query.costs`
- `bound`: a bound on `sum(query.costs .* x)` valid for every solution `x` of
  the subproblem: a lower bound in minimization, an upper bound in
  maximization

In minimization (swap the infinities in maximization):

| `solutions` | `bound` | Meaning |
|---|---|---|
| some | finite | the bound is proved |
| some | `-Inf` | no bound is known, for instance after a heuristic |
| none | finite | nothing worth returning, and the bound proves it |
| none | `Inf` | the subproblem is infeasible |
| none | `-Inf` | `ArgumentError`: column generation would stop without a proof |
"""
struct OracleAnswer
    solutions::Vector{Vector{Float64}}
    bound::Float64
end

# Stands in for the model of a subproblem: column generation writes the reduced
# costs into it, and `solve` answers for the solver.
struct OraclePricer{F}
    solve::F
    variables::Vector{MOI.VariableIndex}
    position::Dict{MOI.VariableIndex,Int}    # of each variable in `variables`
    costs::Vector{Float64}                   # current reduced costs
end

"""
    set_pricer!(solve, decomp, variables)

Price the subproblem that owns `variables` with the function `solve` instead of
its model.

Inputs:
- `solve`: takes an [`OracleQuery`](@ref) and returns an [`OracleAnswer`](@ref)
- `decomp`: the decomposition, modified in place
- `variables`: every original variable of one subproblem, each once; their
  order is the one of the costs `solve` receives and of the solutions it returns

Throws an `ArgumentError` if `variables` are not exactly the variables of one
subproblem.

`solve` replaces the whole subproblem: it enforces every constraint, including
those written in the model, which nothing checks afterwards. It may return
solutions of a relaxation only if no integer solution of the master can use one
that is infeasible. Return the best solution found even if it does not look
improving: smoothing and the subgradient phase read it.

The costs hold no fixed cost and no convexity dual, which Vertigo adds itself.
To see the whole reduced cost of a column, declare a setup variable with
`setup(k)`: its cost then includes the convexity duals.

```julia
decomp, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    cover[_] => master()
end

for k in machines
    set_pricer!(decomp, [x[k, j] for j in jobs]) do query
        values, value = solve_machine(k, query.costs)
        return OracleAnswer([values], value)
    end
end
```
"""
function set_pricer!(solve, decomp::AbstractDecomposition, variables)
    sp_id, sp_variables = _locate_subproblem(decomp, variables)
    position = Dict(var => i for (i, var) in enumerate(sp_variables))
    pricer = OraclePricer(solve, sp_variables, position, zeros(length(sp_variables)))
    return set_pricer!(decomp, sp_id, pricer)
end

# The subproblem that owns `variables`, and its variables in the same order.
function _locate_subproblem(decomp, variables)
    sp_ids = Set{PricingSubproblemId}()
    sp_variables = MOI.VariableIndex[]
    for var in variables
        location = mapped_subproblem_var(decomp, var)
        if isnothing(location)
            throw(ArgumentError("set_pricer!: $var is not a subproblem variable."))
        end
        sp_id, sp_variable = location
        push!(sp_ids, sp_id)
        push!(sp_variables, sp_variable)
    end
    if length(sp_ids) != 1
        throw(ArgumentError(
            "set_pricer!: the variables must belong to one subproblem, " *
            "they belong to $(length(sp_ids))."
        ))
    end
    sp_id = only(sp_ids)
    if !allunique(sp_variables)
        throw(ArgumentError("set_pricer!: a variable is listed twice."))
    end
    missing_variables = setdiff(subproblem_variables(decomp, sp_id), sp_variables)
    if !isempty(missing_variables)
        names = [mapped_original_var(decomp, sp_id, var) for var in missing_variables]
        throw(ArgumentError(
            "set_pricer!: variables of the subproblem are missing: $(join(names, ", "))."
        ))
    end
    return sp_id, sp_variables
end

function MOI.set(
    pricer::OraclePricer, ::MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}},
    objective::MOI.ScalarAffineFunction{Float64}
)
    return _write_costs!(pricer, objective)
end

function get_pricing_subprob_optimizer(::ExactStage, sp::PricingSubproblem{<:OraclePricer})
    return moi_pricing_sp(sp)
end

function optimize_pricing_problem!(
    ws::ColGenWorkspace, sp_id, ::PricingSubproblem{<:OraclePricer},
    pricer::OraclePricer, _mast_dual_sol, _stab_changes_mast_dual_sol
)
    minimize = is_minimization(ws)
    sense = minimize ? MOI.MIN_SENSE : MOI.MAX_SENSE
    # A copy: `solve` may work in place on the costs it receives.
    answer = pricer.solve(OracleQuery(copy(pricer.costs), sense))

    if isempty(answer.solutions)
        return _pricing_without_solution(sp_id, answer.bound, minimize)
    end
    columns = [_oracle_column(sp_id, pricer, values) for values in answer.solutions]
    best = minimize ? minimum : maximum
    value = best(column.solution.obj_value for column in columns)
    return PricingSolution(false, false, value, answer.bound, columns)
end

function _pricing_without_solution(sp_id, bound, minimize)
    if bound == (minimize ? -Inf : Inf)
        throw(ArgumentError(
            "The pricer of subproblem $sp_id returned neither a solution nor a " *
            "bound: column generation cannot tell whether it has converged."
        ))
    end
    # The optimum over no solution: the subproblem is infeasible.
    is_infeasible = bound == (minimize ? Inf : -Inf)
    return PricingSolution(is_infeasible, false, bound, bound, PricingPrimalSolution[])
end

function _oracle_column(sp_id, pricer, values)
    if length(values) != length(pricer.variables)
        throw(DimensionMismatch(
            "The pricer of subproblem $sp_id returned a solution of " *
            "$(length(values)) values for $(length(pricer.variables)) variables."
        ))
    end
    value = sum(pricer.costs .* values)
    entries = collect(zip(pricer.variables, values))
    return PricingPrimalSolution(sp_id, _SpSolution(sp_id, value, entries))
end
