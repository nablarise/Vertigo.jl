# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

# Solutions found outside Vertigo: the initial solution and what the primal
# heuristic callback returns. `BranchCutPriceConfig` documents their format.

"""
    _add_external_solution!(space, solution)

Turn `solution` into columns of the master, and make it the incumbent if it
improves the current one. Its objective is computed from the master data.

Throws an `ArgumentError` if `solution` is not feasible, before any change to
the master. Branching constraints are not checked: a solution outside the
current node is still a solution of the problem.
"""
function _add_external_solution!(space::BranchCutPriceWorkspace, solution)
    decomp = bp_decomp(space.ws)
    copies, pure_master_values = _split_external_solution(decomp, solution)
    for sol in copies
        _check_subproblem_solution(decomp, sol, space.tol)
    end
    _check_pure_master_values(decomp, pure_master_values, space.tol)
    _check_master_rows(decomp, copies, pure_master_values, space.tol)

    incumbent = _insert_external_solution!(space, copies, pure_master_values)
    if _is_improving_incumbent(space, incumbent)
        _set_improving_incumbent!(space, incumbent)
    end
    return nothing
end

_solution_parts(solution::AbstractDict) = (solution,)
_solution_parts(solution) = solution

# Split a solution into one subproblem solution per used copy, and the values
# of the pure master variables.
function _split_external_solution(decomp, solution)
    copies = _SpSolution[]
    pure_master_values = Dict{MOI.VariableIndex,Float64}(
        pmv.id => 0.0 for pmv in pure_master_variables(decomp)
    )
    for part in _solution_parts(solution)
        entries = Dict{PricingSubproblemId,Vector{Tuple{MOI.VariableIndex,Float64}}}()
        for (orig_var, value) in part
            sp_location = mapped_subproblem_var(decomp, orig_var)
            if isnothing(sp_location)
                y = mapped_pure_master_var(decomp, orig_var)
                isnothing(y) && throw(ArgumentError(
                    "External solution: $orig_var is not a variable of the decomposition."
                ))
                pure_master_values[y] += value
            elseif abs(value) > ZERO_TOL
                sp_id, sp_var = sp_location
                sp_entries = get!(() -> Tuple{MOI.VariableIndex,Float64}[], entries, sp_id)
                push!(sp_entries, (sp_var, Float64(value)))
            end
        end
        for (sp_id, sp_entries) in entries
            push!(copies, _external_sp_solution(sp_id, sp_entries))
        end
    end
    _add_empty_copies!(copies, decomp)
    return copies, pure_master_values
end

# No pricing problem produced this solution: its pricing objective is 0.
function _external_sp_solution(sp_id, entries::Vector{Tuple{MOI.VariableIndex,Float64}})
    return _SpSolution(sp_id, 0.0, entries)
end

# A copy that the lower multiplicity requires and that the solution leaves at
# zero is an empty column. With a setup variable, an empty column counts for
# nothing in the convexity rows.
function _add_empty_copies!(copies::Vector{_SpSolution}, decomp)
    for sp_id in subproblem_ids(decomp)
        if !has_setup_variable(decomp, sp_id)
            lower_multiplicity, _ = convexity_bounds(decomp, sp_id)
            nb_copies = count(sol -> subproblem_id(sol) == sp_id, copies)
            for _ in (nb_copies + 1):lower_multiplicity
                push!(copies, _external_sp_solution(sp_id, Tuple{MOI.VariableIndex,Float64}[]))
            end
        end
    end
    return nothing
end

function _check_subproblem_solution(decomp, sol, tol)
    sp_id = subproblem_id(sol)
    model = sp_model(decomp, sp_id)
    values = Dict(nonzero_entries(sol))
    for (F, S) in MOI.get(model, MOI.ListOfConstraintTypesPresent())
        for ci in MOI.get(model, MOI.ListOfConstraintIndices{F,S}())
            func = MOI.get(model, MOI.ConstraintFunction(), ci)
            set = MOI.get(model, MOI.ConstraintSet(), ci)
            activity = MOI.Utilities.eval_variables(
                var -> get(values, var, 0.0), model, func
            )
            if MOI.Utilities.distance_to_set(activity, set) > tol
                throw(ArgumentError(
                    "External solution: a copy of subproblem $(sp_id.value) violates " *
                    "$(_constraint_label(model, ci)): $activity is not in $set."
                ))
            end
        end
    end
    return nothing
end

function _constraint_label(model, ci)
    name = MOI.get(model, MOI.ConstraintName(), ci)
    return isempty(name) ? "constraint $(ci.value)" : "constraint $name"
end

# A constraint on a single variable has no name.
function _constraint_label(model, ci::MOI.ConstraintIndex{MOI.VariableIndex})
    var = MOI.get(model, MOI.ConstraintFunction(), ci)
    return "the domain of variable $(MOI.get(model, MOI.VariableName(), var))"
end

function _check_pure_master_values(
    decomp, pure_master_values::Dict{MOI.VariableIndex,Float64}, tol
)
    for pmv in pure_master_variables(decomp)
        value = pure_master_values[pmv.id]
        lb, ub = pure_master_bounds(decomp, pmv)
        fractional = pure_master_is_integer(decomp, pmv) && abs(value - round(value)) > tol
        if value < lb - tol || value > ub + tol || fractional
            name = MOI.get(master_model(decomp), MOI.VariableName(), pmv.id)
            throw(ArgumentError(
                "External solution: master variable $name is $value, outside its domain."
            ))
        end
    end
    return nothing
end

function _check_master_rows(
    decomp, copies::Vector{_SpSolution},
    pure_master_values::Dict{MOI.VariableIndex,Float64}, tol
)
    activities = _master_row_activities(decomp, copies, pure_master_values)
    model = master_model(decomp)
    for (row, rhs) in coupling_constraints(decomp)
        activity = get(activities, row, 0.0)
        if _row_violation(row.kind, activity, rhs) > tol
            label = with_typed_ci(ci -> _constraint_label(model, ci), row)
            throw(ArgumentError(
                "External solution: master $label is violated, " *
                "its left-hand side is $activity and its right-hand side $rhs."
            ))
        end
    end
    for sp_id in subproblem_ids(decomp)
        lb, ub = convexity_bounds(decomp, sp_id)
        for (rows, bound) in (
            (convexity_lb_pairs(decomp), lb), (convexity_ub_pairs(decomp), ub)
        )
            if haskey(rows, sp_id)
                row = rows[sp_id]
                activity = get(activities, row, 0.0)
                if _row_violation(row.kind, activity, bound) > tol
                    throw(ArgumentError(
                        "External solution: it uses $activity copies of subproblem " *
                        "$(sp_id.value), which allows $lb to $ub."
                    ))
                end
            end
        end
    end
    return nothing
end

function _row_violation(kind, activity, rhs)
    if kind == SAF_EQ || kind == VI_EQ
        return abs(activity - rhs)
    elseif kind == SAF_LEQ || kind == VI_LEQ
        return activity - rhs
    end
    return rhs - activity
end

function _master_row_activities(
    decomp, copies::Vector{_SpSolution},
    pure_master_values::Dict{MOI.VariableIndex,Float64}
)
    activities = Dict{TaggedCI,Float64}()
    function add!(row, value)
        activities[row] = get(activities, row, 0.0) + value
        return nothing
    end
    for sol in copies
        sp_id = subproblem_id(sol)
        # They include the convexity rows when there is a setup variable.
        for (row, coeff) in compute_column_coupling_coefficients(decomp, sp_id, sol)
            add!(row, coeff)
        end
        if !has_setup_variable(decomp, sp_id)
            if has_convexity_lb(decomp, sp_id)
                add!(convexity_lb_ci(decomp, sp_id), 1.0)
            end
            if has_convexity_ub(decomp, sp_id)
                add!(convexity_ub_ci(decomp, sp_id), 1.0)
            end
        end
    end
    for pmv in pure_master_variables(decomp)
        for entry in pure_master_coupling_coefficients(decomp, pmv)
            add!(entry.constraint_id, entry.coefficient * pure_master_values[pmv.id])
        end
    end
    return activities
end

# Insert the columns missing from the pool, and return the solution in terms
# of master variables.
function _insert_external_solution!(
    space::BranchCutPriceWorkspace, copies::Vector{_SpSolution},
    pure_master_values::Dict{MOI.VariableIndex,Float64}
)
    decomp = bp_decomp(space.ws)
    pool = bp_pool(space.ws)
    new_columns = ColGen.GeneratedColumns([
        ColGen.PricingPrimalSolution(subproblem_id(sol), sol) for sol in copies
    ])
    # Outside of column generation, the master has the original costs, as in
    # Phase 0.
    ColGen.insert_columns!(space.ws, ColGen.Phase0(), new_columns)

    multiplicities = Dict{MOI.VariableIndex,Int}()
    for sol in copies
        col_var = _find_column(pool, sol)
        multiplicities[col_var] = get(multiplicities, col_var, 0) + 1
    end
    integral = Tuple{MOI.VariableIndex,Int}[
        (col_var, n) for (col_var, n) in multiplicities
    ]
    continuous = Tuple{MOI.VariableIndex,Float64}[]
    for pmv in pure_master_variables(decomp)
        value = pure_master_values[pmv.id]
        if abs(value) > space.tol
            if pure_master_is_integer(decomp, pmv)
                push!(integral, (pmv.id, round(Int, value)))
            else
                push!(continuous, (pmv.id, value))
            end
        end
    end
    var_values = Dict{MOI.VariableIndex,Float64}(integral)
    merge!(var_values, Dict(continuous))
    objective = _master_objective(decomp, pool, var_values)
    return ColGen.MasterIpPrimalSol(objective, integral, continuous)
end

function _find_column(pool, sol)
    for (col_var, rec) in columns_for_subproblem(pool, subproblem_id(sol))
        if rec.solution.fingerprint == sol.fingerprint
            return col_var
        end
    end
    error("No column of the pool matches a solution that was just inserted.")
end

# Call the primal heuristic of the user on the master LP solution of the node.
function _run_primal_heuristic!(
    space::BranchCutPriceWorkspace, cg_output::ColGen.ColGenOutput
)
    values = ColGen.master_lp_primal_values(cg_output)
    x = project_to_original(
        bp_decomp(space.ws), bp_pool(space.ws), var -> get(values, var, 0.0)
    )
    solution = space.primal_heuristic(x)
    if !isnothing(solution)
        _add_external_solution!(space, solution)
        _recompute_global_dual_bound!(space)
    end
    return nothing
end
