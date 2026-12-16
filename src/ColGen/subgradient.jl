# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

# ────────────────────────────────────────────────────────────────────────────────────────
# SUBGRADIENT PHASE
#
# The dual values maximize the Lagrangian bound by deflected subgradient steps
# instead of coming from the master LP, which is never solved in this phase. The
# convexity duals stay at 0: the bound already counts each subproblem with its
# multiplicity.
# ────────────────────────────────────────────────────────────────────────────────────────

# First guess of the distance from the best bound to the optimum, and the one
# under which the bound no longer moves, relative to the bound.
const SUBGRADIENT_INITIAL_GAP = 0.2
const SUBGRADIENT_FINAL_GAP = 1e-6
# Iterations without progress before the guess shrinks, and by how much.
const SUBGRADIENT_PATIENCE = 10
const SUBGRADIENT_SHRINK = 0.5
# Share of the previous direction kept in the new one.
const SUBGRADIENT_DEFLECTION = 0.7
# Relative gain of the bound that counts as progress.
const SUBGRADIENT_PROGRESS_TOL = 1e-5

"""
    SubgradientMasterResult

What the subgradient phase gives the column generation loop in place of a
master LP solution: dual values, and neither a primal solution nor a value.
"""
struct SubgradientMasterResult
    dual_sol::MasterDualSolution
end

is_infeasible(::SubgradientMasterResult) = false
is_unbounded(::SubgradientMasterResult) = false
get_obj_val(::SubgradientMasterResult) = nothing
get_primal_sol(::SubgradientMasterResult) = nothing
get_dual_sol(result::SubgradientMasterResult) = result.dual_sol

_sense(ws::ColGenWorkspace) = is_minimization(ws) ? 1.0 : -1.0

# ── Start of the phase ───────────────────────────────────────────────────────

# Project a dual value on the sign its constraint allows. Vertigo normalizes
# the signs: a "≥" row has a dual ≥ 0 in minimization, ≤ 0 in maximization.
function _project_dual(row::TaggedCI, value, sense)
    if row.kind in (SAF_EQ, VI_EQ)
        return value
    elseif row.kind in (SAF_GEQ, VI_GEQ)
        return sense * max(0.0, sense * value)
    else
        return sense * min(0.0, sense * value)
    end
end

# The bound is infinite as soon as a variable can grow without limit.
function _check_bounded_lagrangian(decomp)
    for sp_id in subproblem_ids(decomp)
        if !isfinite(last(convexity_bounds(decomp, sp_id)))
            throw(ArgumentError("The subgradient needs a finite upper multiplicity, subproblem $sp_id has none."))
        end
    end
    for y in pure_master_variables(decomp)
        if !all(isfinite, pure_master_bounds(decomp, y))
            throw(ArgumentError("The subgradient needs finite bounds on the pure master variables, $(y.id) has none."))
        end
    end
    return nothing
end

# Price each row at its cheapest variable, so that no variable of a covering
# row starts with an improving reduced cost.
function _initial_duals(ws::ColGenWorkspace)
    decomp = ws.decomp
    sense = _sense(ws)
    price = Dict{TaggedCI,Float64}()
    function cheapen!(entries, cost)
        for entry in entries
            if entry.coefficient > 0
                row = entry.constraint_id
                price[row] = min(get(price, row, Inf), sense * cost / entry.coefficient)
            end
        end
    end
    for sp_id in subproblem_ids(decomp), z in subproblem_variables(decomp, sp_id)
        cheapen!(coupling_coefficients(decomp, sp_id, z), original_cost(decomp, sp_id, z))
    end
    for y in pure_master_variables(decomp)
        cheapen!(pure_master_coupling_coefficients(decomp, y), pure_master_cost(decomp, y))
    end
    return Dict(row => sense * value for (row, value) in price)
end

function _row_rhs(model, row::TaggedCI)
    return with_typed_ci(ci -> _rhs(MOI.get(model, MOI.ConstraintSet(), ci)), row)
end

function setup_reformulation!(ws::ColGenWorkspace, ::SubgradientPhase)
    _check_bounded_lagrangian(ws.decomp)
    state = ws.subgradient
    model = master_model(ws.decomp)
    sense = _sense(ws)

    rows = TaggedCI[row for (row, _) in coupling_constraints(ws.decomp)]
    append!(rows, (bc.constraint_index for bc in ws.branching_constraints))
    append!(rows, (cut.constraint_index for cut in ws.robust_cuts))
    start = _initial_duals(ws)

    state.rhs = Dict(row => _row_rhs(model, row) for row in rows)
    state.duals = Dict(row => _project_dual(row, get(start, row, 0.0), sense) for row in rows)
    state.best_duals = copy(state.duals)
    state.best_value = -Inf
    state.direction = Dict(row => 0.0 for row in rows)
    state.gap = SUBGRADIENT_INITIAL_GAP
    state.stall = 0
    state.active = true
    return nothing
end

function teardown_reformulation!(ws::ColGenWorkspace, ::SubgradientPhase)
    ws.subgradient.active = false
    return nothing
end

# ── Iteration ────────────────────────────────────────────────────────────────

function _subgradient_master_result(master, ws::ColGenWorkspace)
    state = ws.subgradient
    empty!(state.choices)
    duals = copy(state.duals)
    value = _recompute_cost(DualMoiSolution(0.0, duals), moi_master(master))
    return SubgradientMasterResult(
        MasterDualSolution(DualMoiSolution(value, duals), master.coupling_constraint_ids)
    )
end

# The loop only keeps improving columns, but the subgradient also needs the
# others: a subproblem with a positive lower multiplicity always takes part.
# This is the one call that sees every solution of the pricing.
function column_reduced_cost(
    ws::ColGenWorkspace, phase::SubgradientPhase, sol::PricingPrimalSolution,
    mast_dual_sol::MasterDualSolution
)
    rc = sol.solution.obj_value +
        _objective_cost(phase, subproblem_fixed_cost(ws.decomp, sol.sp_id))
    sense = _sense(ws)
    choices = ws.subgradient.choices
    if !haskey(choices, sol.sp_id) || sense * rc < sense * first(choices[sol.sp_id])
        choices[sol.sp_id] = (rc, _column_row_coefficients(ws, sol.sp_id, sol.solution))
    end
    return rc
end

# Subgradient of the Lagrangian bound: what each row lacks in its solution.
function _subgradient(ws::ColGenWorkspace)
    decomp = ws.decomp
    state = ws.subgradient
    sense = _sense(ws)
    slack = copy(state.rhs)
    for (sp_id, (rc, coefficients)) in state.choices
        conv_lb, conv_ub = convexity_bounds(decomp, sp_id)
        multiplicity = sense * rc < 0 ? conv_ub : conv_lb
        for (row, coefficient) in coefficients
            if haskey(slack, row)
                slack[row] -= multiplicity * coefficient
            end
        end
    end
    for y in pure_master_variables(decomp)
        entries = pure_master_coupling_coefficients(decomp, y)
        rc = pure_master_cost(decomp, y) -
            sum(e.coefficient * state.duals[e.constraint_id] for e in entries; init=0.0)
        lb, ub = pure_master_bounds(decomp, y)
        for entry in entries
            slack[entry.constraint_id] -= entry.coefficient * (sense * rc > 0 ? lb : ub)
        end
    end
    return slack
end

# Update the best bound and the guessed gap, then move the duals. Values are
# multiplied by the sense: the bound always increases.
function _step_subgradient!(ws::ColGenWorkspace, dual_bound)
    state = ws.subgradient
    sense = _sense(ws)
    value = sense * dual_bound
    scale = max(1.0, abs(value))

    state.stall = value > state.best_value + SUBGRADIENT_PROGRESS_TOL * scale ? 0 : state.stall + 1
    if value > state.best_value
        state.best_value = value
        state.best_duals = copy(state.duals)
    end
    target = state.best_value + state.gap * max(1.0, abs(state.best_value))
    if !isnothing(ws.ip_primal_bound)
        target = min(target, sense * ws.ip_primal_bound)
    end

    slack = _subgradient(ws)
    for (row, missing_activity) in slack
        state.direction[row] = missing_activity + SUBGRADIENT_DEFLECTION * state.direction[row]
    end
    if state.stall >= SUBGRADIENT_PATIENCE
        state.stall = 0
        state.gap *= SUBGRADIENT_SHRINK
        state.duals = copy(state.best_duals)
    end

    norm2 = sum(abs2, values(state.direction); init=0.0)
    if norm2 < 1e-12
        state.gap = 0.0    # every row is satisfied: no direction left
        return nothing
    end
    step = sense * max(0.0, target - value) / norm2
    for (row, direction) in state.direction
        state.duals[row] = _project_dual(row, state.duals[row] + step * direction, sense)
    end
    return nothing
end

function after_colgen_iteration(
    ws::ColGenWorkspace, ::SubgradientPhase, ::ExactStage, ::Int64, _stab,
    output::ColGenIterationOutput, _incumbent_dual_bound, _ip_primal_sol
)
    if !output.subproblem_infeasible
        _step_subgradient!(ws, output.dual_bound)
    end
    return nothing
end

# ── End of the phase ─────────────────────────────────────────────────────────

function stop_colgen_phase(
    ws::ColGenWorkspace, phase::SubgradientPhase, output::ColGenIterationOutput,
    incumbent_dual_bound, _ip_primal_sol, iteration
)
    return output.subproblem_infeasible ||
        iteration > min(phase.max_iterations, max_cg_iterations(ws)) ||
        ws.subgradient.gap < SUBGRADIENT_FINAL_GAP ||
        _dual_bound_dominated(ws, incumbent_dual_bound, ws.ip_primal_bound) ||
        time_limit_reached(ws)
end

function new_phase_output(
    ::Type{<:ColGenPhaseOutput}, ws::ColGenWorkspace, _min_sense, ::SubgradientPhase,
    _stage, output::ColGenIterationOutput, _iteration, incumbent_dual_bound
)
    pruned = _dual_bound_dominated(ws, incumbent_dual_bound, ws.ip_primal_bound)
    # The next phase counts its iterations from 1: `max_cg_iterations` limits
    # the ones that solve the master LP.
    return ColGenPhaseOutput(
        nothing, incumbent_dual_bound, 1, false, false,
        output.subproblem_infeasible, pruned, nothing
    )
end

function next_phase(::ColGenPhaseIterator, ::SubgradientPhase, o::ColGenPhaseOutput)
    if o.subproblem_infeasible || o.ip_pruned
        return nothing
    end
    return Phase0()
end
