# Copyright (c) 2025 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

# ── Pricing strategy ──────────────────────────────────────────────────────────

struct DefaultPricingStrategy{I}
    pricing_sps::I
end

function get_pricing_strategy(ws::ColGenWorkspace, ::CGPhase)
    return DefaultPricingStrategy(get_pricing_subprobs(ws))
end

pricing_strategy_iterate(s::DefaultPricingStrategy) = iterate(s.pricing_sps)
pricing_strategy_iterate(s::DefaultPricingStrategy, state) = iterate(s.pricing_sps, state)

# ── Pricing solution ──────────────────────────────────────────────────────────

"""
    PricingPrimalSolution

Primal solution returned by a single pricing subproblem.

Wraps the sparse variable–value pairs (`solution`) together with the
subproblem identity (`sp_id`).

`solution.obj_value` is the raw subproblem value `Σⱼ rc(zⱼ)·zⱼ`. A pricer
returns raw subproblem values; the framework adds the fixed cost `fₖ` (by
phase) and the convexity duals ν in [`column_reduced_cost`](@ref), from
which the column generation loop decides whether the column improves.
"""
struct PricingPrimalSolution
    sp_id::PricingSubproblemId
    solution::_SpSolution
end

"""
    PricingSolution

Raw optimizer output for a single pricing subproblem call.

Captures termination information (`is_infeasible`, `is_unbounded`),
objective bounds, and every primal solution found by the optimizer.
A `PricingSolution` is transient: it is produced by
[`optimize_pricing_problem!`](@ref), inspected once, and discarded.

## Bound semantics

The two bounds correspond to the standard primal/dual pair of the
**subproblem optimization** (not the master):

- `primal_bound`: objective value of the best *feasible* solution found.
- `dual_bound`: best known bound on the subproblem *optimum* (e.g., from
  an internal LP relaxation or branch-and-bound).

A pricer returns raw subproblem values; the framework adds the fixed cost
`fₖ` (by phase) and the convexity duals ν. Both bounds, and the value of
each column in `primal_sols`, are values of the subproblem objective
`(c - πA)ᵀz̄` alone: [`compute_dual_bound`](@ref) adds `fₖ` and ν to the
bounds (Sadykov, *Modern Branch-Cut-and-Price*, 2019, §2.2.1), and
[`column_reduced_cost`](@ref) adds them to each column.

When the subproblem is solved to optimality (exact pricing),
both values are equal.  The distinction matters for **heuristic pricing**,
where the solver returns a feasible solution without proving optimality.

These bounds are used differently at the master level:

- `dual_bound` → feeds the *valid* master dual bound via
  [`compute_dual_bound`](@ref). This bound is tight and drives the
  convergence test (LP gap closed?).
- `primal_bound` → feeds the *pseudo* dual bound, which is weaker
  (uses feasible SP values instead of proven optima). The pseudo bound
  is used only by stabilization: a looser bound avoids deactivating
  smoothing prematurely after a heuristic pricing round.

See also [`GeneratedColumns`](@ref), which accumulates only the
*improving* solutions across all subproblems within one column
generation iteration.
"""
struct PricingSolution
    is_infeasible::Bool
    is_unbounded::Bool
    primal_bound::Float64
    dual_bound::Float64
    primal_sols::Vector{PricingPrimalSolution}
end

is_infeasible(sol::PricingSolution) = sol.is_infeasible
is_unbounded(sol::PricingSolution) = sol.is_unbounded
get_primal_sols(sol::PricingSolution) = sol.primal_sols
get_primal_bound(sol::PricingSolution) = sol.primal_bound
get_dual_bound(sol::PricingSolution) = sol.dual_bound

# ── Set of columns ────────────────────────────────────────────────────────────

"""
    GeneratedColumns

Accumulator for improving columns across all subproblems within one
column generation iteration.

Unlike [`PricingSolution`](@ref), which is the raw output of a single
subproblem call (including infeasibility flags and bounds),
`GeneratedColumns` retains in `collection` only the solutions whose reduced
cost is improving. These are the columns that will be inserted into the
restricted master problem.

Columns are added via [`push_in_set!`](@ref). The column generation loop
calls it only for columns whose [`column_reduced_cost`](@ref) improves.

`best_solutions` holds, for each subproblem, the pricing solution of best
reduced cost, improving or not, set with [`set_best_solution!`](@ref). The
smoothing reads the subgradient of the Lagrangian function from them.
"""
struct GeneratedColumns
    collection::Vector{PricingPrimalSolution}
    best_solutions::Dict{PricingSubproblemId,PricingPrimalSolution}
end

GeneratedColumns(collection) = GeneratedColumns(
    collection, Dict{PricingSubproblemId,PricingPrimalSolution}()
)

function set_of_columns(::ColGenWorkspace)
    return GeneratedColumns(PricingPrimalSolution[])
end

"""
    push_in_set!(set, sol) -> Bool

Add the column `sol` to `set` and return `true`.

It does not filter: the column generation loop decides beforehand, from
[`column_reduced_cost`](@ref), whether the column improves.
"""
function push_in_set!(set::GeneratedColumns, sol::PricingPrimalSolution)
    push!(set.collection, sol)
    return true
end

"""
    set_best_solution!(set, sp_id, sol)

Record `sol` as the pricing solution of best reduced cost of subproblem
`sp_id` in this iteration.
"""
function set_best_solution!(set::GeneratedColumns, sp_id, sol::PricingPrimalSolution)
    set.best_solutions[sp_id] = sol
    return nothing
end

# ── Pricing subproblem optimizer ──────────────────────────────────────────────

"""
    SubproblemMoiOptimizer

Exact pricing optimizer that solves the subproblem via `MOI.optimize!`.

Selected by [`get_pricing_subprob_optimizer`](@ref) for the
[`ExactStage`](@ref) pricing stage.
"""
struct SubproblemMoiOptimizer end

get_pricing_subprob_optimizer(::ExactStage, ::PricingSubproblem) = SubproblemMoiOptimizer()

# ── Convexity dual helper ─────────────────────────────────────────────────────

function _get_convexity_dual(mast_dual_sol::MasterDualSolution, convexity_dict, sp_id)
    haskey(convexity_dict, sp_id) || return 0.0
    return _dual_value(mast_dual_sol, convexity_dict[sp_id])
end

"""
    column_reduced_cost(ws, phase, sol, mast_dual_sol) -> Float64

Return the reduced cost of the column `sol` in `phase`.

A pricer returns raw subproblem values; the framework adds the fixed cost
`fₖ` (by phase) and the convexity duals ν. The implicit setup variable
`y_k = 1` adds its own reduced cost to the raw value:
`sol.solution.obj_value + cost_phase(fₖ) − ν_lb − ν_ub`, with ν read from
`mast_dual_sol`.

A subproblem with a declared setup variable (see
[`has_setup_variable`](@ref)) has no fixed cost, and the reduced cost of its
setup variable already holds `−ν_lb − ν_ub`: the raw value is returned as is.
"""
function column_reduced_cost(
    ws::ColGenWorkspace, phase::CGPhase, sol::PricingPrimalSolution,
    mast_dual_sol::MasterDualSolution
)
    sp_id = sol.sp_id
    if has_setup_variable(ws.decomp, sp_id)
        return sol.solution.obj_value
    else
        ν_lb = _get_convexity_dual(mast_dual_sol, convexity_lb_pairs(ws.decomp), sp_id)
        ν_ub = _get_convexity_dual(mast_dual_sol, convexity_ub_pairs(ws.decomp), sp_id)
        fk = subproblem_fixed_cost(ws.decomp, sp_id)
        return sol.solution.obj_value + _objective_cost(phase, fk) - ν_lb - ν_ub
    end
end

# ── Optional subproblem ───────────────────────────────────────────────────────

"""
    is_subproblem_optional(ws, sp_id) -> Bool

Return `true` when the lower multiplicity of subproblem `sp_id` is zero: the
master may leave it unused, so an infeasible pricing does not make the master
infeasible.
"""
function is_subproblem_optional(ws::ColGenWorkspace, sp_id)
    conv_lb, _ = convexity_bounds(ws.decomp, sp_id)
    return conv_lb <= 0
end

# ── optimize_pricing_problem! ─────────────────────────────────────────────────

"""
    optimize_pricing_problem!(ws, sp_id, pricing_sp, ::SubproblemMoiOptimizer, mast_dual_sol, stab_changes_mast_dual_sol) -> PricingSolution

Solve the pricing subproblem `sp_id` with `MOI.optimize!` and return its
bounds and its optimal solution as a column.

A pricer returns raw subproblem values; the framework adds the fixed cost
`fₖ` (by phase) and the convexity duals ν. The primal bound and the column
value are the subproblem objective value `Σⱼ rc(zⱼ)·zⱼ`. The dual bound is the
one the solver proved, which differs when it stops within its gap tolerance.
Every solution found is returned, improving or not: the column generation loop
decides from [`column_reduced_cost`](@ref).
"""
function optimize_pricing_problem!(
    ws::ColGenWorkspace,
    sp_id,
    pricing_sp::PricingSubproblem,
    ::SubproblemMoiOptimizer,
    mast_dual_sol::MasterDualSolution,
    stab_changes_mast_dual_sol
)
    sp_model = moi_pricing_sp(pricing_sp)
    sp_sense = is_minimization(ws) ? MOI.MIN_SENSE : MOI.MAX_SENSE
    MOI.set(sp_model, MOI.ObjectiveSense(), sp_sense)
    MOI.optimize!(sp_model)

    status = MOI.get(sp_model, MOI.TerminationStatus())
    is_inf = status == MOI.INFEASIBLE
    is_unb = status == MOI.DUAL_INFEASIBLE || status == MOI.INFEASIBLE_OR_UNBOUNDED

    if is_inf || is_unb
        return PricingSolution(is_inf, is_unb, 0.0, 0.0, PricingPrimalSolution[])
    end

    sp_obj = MOI.get(sp_model, MOI.ObjectiveValue())
    sp_bound = MOI.get(sp_model, MOI.ObjectiveBound())

    # Extract solution — filter to SP decision variables
    sp_vars = Set(subproblem_variables(ws.decomp, sp_id))
    all_vals = get_primal_solution(sp_model)
    entries = Tuple{MOI.VariableIndex,Float64}[]
    for (var, val) in all_vals
        if var in sp_vars
            push!(entries, (var, val))
        end
    end
    sol = _SpSolution(sp_id, sp_obj, entries)

    primal_sol = PricingPrimalSolution(sp_id, sol)

    return PricingSolution(false, false, sp_obj, sp_bound, [primal_sol])
end
