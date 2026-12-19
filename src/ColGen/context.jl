# Copyright (c) 2025 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

# ────────────────────────────────────────────────────────────────────────────────────────
# IP PRIMAL SOLUTION
# ────────────────────────────────────────────────────────────────────────────────────────

"""
    MasterIpPrimalSol

An IP-feasible primal solution of the restricted master problem,
expressed in terms of master variables (columns and pure master
variables).

# Fields
- `obj_value`: objective value of the solution.
- `non_zero_integral`: integer variables (columns or pure master)
  with nonzero multiplicity.
- `non_zero_continuous`: continuous pure master variables with
  nonzero value, and columns with a fractional value. The columns of
  a subproblem then average to one of its solutions, with every
  integer variable integral.
"""
struct MasterIpPrimalSol
    obj_value::Float64
    non_zero_integral::Vector{Tuple{MOI.VariableIndex,Int}}
    non_zero_continuous::Vector{Tuple{MOI.VariableIndex,Float64}}
end

function MasterIpPrimalSol(
    obj_value::Float64,
    non_zero_integral::Vector{Tuple{MOI.VariableIndex,Int}}
)
    return MasterIpPrimalSol(
        obj_value, non_zero_integral,
        Tuple{MOI.VariableIndex,Float64}[]
    )
end

# ────────────────────────────────────────────────────────────────────────────────────────
# MASTER WRAPPER
# ────────────────────────────────────────────────────────────────────────────────────────

struct Master{MoiModel}
    moi_master::MoiModel
    convexity_constraints_ub::Dict{PricingSubproblemId,TaggedCI}
    convexity_constraints_lb::Dict{PricingSubproblemId,TaggedCI}
    eq_art_vars::Dict{TaggedCI,Tuple{MOI.VariableIndex,MOI.VariableIndex}}
    leq_art_vars::Dict{TaggedCI,MOI.VariableIndex}
    geq_art_vars::Dict{TaggedCI,MOI.VariableIndex}
    coupling_constraint_ids::Vector{TaggedCI}
end

moi_master(m::Master) = m.moi_master

# ────────────────────────────────────────────────────────────────────────────────────────
# PRICING SUBPROBLEM WRAPPER
# ────────────────────────────────────────────────────────────────────────────────────────

struct PricingSubproblem{M}
    moi_model::M
end

moi_pricing_sp(sp::PricingSubproblem) = sp.moi_model

# ────────────────────────────────────────────────────────────────────────────────────────
# ACTIVE BRANCHING CONSTRAINT
# ────────────────────────────────────────────────────────────────────────────────────────

"""
    ActiveBranchingConstraint

A branching constraint currently active in the master LP. Maps a MOI constraint
(added via `LocalCutTracker`) to the original variable it branches on.
"""
struct ActiveBranchingConstraint{X}
    constraint_index::TaggedCI
    orig_var::X
end

# ────────────────────────────────────────────────────────────────────────────────────────
# ACTIVE ROBUST CUT
# ────────────────────────────────────────────────────────────────────────────────────────

"""
    ActiveRobustCut{X}

A robust cut currently active in the master LP. Maps a MOI constraint
to the original-variable coefficients of the cut.
`X` is the original variable key type (matching `DWReformulation{X}`).
"""
struct ActiveRobustCut{X}
    constraint_index::TaggedCI
    coefficients::Dict{X,Float64}
end

# ────────────────────────────────────────────────────────────────────────────────────────
# SUBGRADIENT STATE
# ────────────────────────────────────────────────────────────────────────────────────────

"""
    SubgradientState

Dual values of the subgradient phase and what its next step depends on.

`best_value` is multiplied by the sense of the problem, so that the method
always maximizes.
"""
Base.@kwdef mutable struct SubgradientState
    active::Bool = false
    duals::Dict{TaggedCI,Float64} = Dict{TaggedCI,Float64}()
    best_duals::Dict{TaggedCI,Float64} = Dict{TaggedCI,Float64}()
    direction::Dict{TaggedCI,Float64} = Dict{TaggedCI,Float64}()
    # Best solution of each subproblem in the last pricing.
    oracle_sols::Dict{PricingSubproblemId,_SpSolution} =
        Dict{PricingSubproblemId,_SpSolution}()
    best_value::Float64 = -Inf
    gap::Float64 = 0.0       # guessed distance to the optimum, relative
    stall::Int = 0
end

# ────────────────────────────────────────────────────────────────────────────────────────
# COLGEN WORKSPACE
# ────────────────────────────────────────────────────────────────────────────────────────

"""
    ColGenWorkspace{D}

Column generation workspace. Owns the decomposition, column pool,
artificial variable tracking, and mutable runtime state.

MOI models and convexity constraint indices are owned by `decomp`
(`DWReformulation`), not by this struct.

Type parameters:
  - D: AbstractDecomposition implementation
"""
mutable struct ColGenWorkspace{D<:AbstractDecomposition}
    decomp::D
    pool::ColumnPool
    # TODO: support non-robust cuts
    eq_art_vars::Dict{TaggedCI,Tuple{MOI.VariableIndex,MOI.VariableIndex}}
    leq_art_vars::Dict{TaggedCI,MOI.VariableIndex}
    geq_art_vars::Dict{TaggedCI,MOI.VariableIndex}
    ip_incumbent::Union{Nothing,MasterIpPrimalSol}
    ip_primal_bound::Union{Nothing,Float64}
    branching_constraints::Vector{ActiveBranchingConstraint}
    robust_cuts::Vector{ActiveRobustCut}
    smoothing_alpha::Float64
    max_cg_iterations::Int
    max_misprice_iterations::Int
    subgradient_iterations::Int
    subgradient::SubgradientState
    time_limit::Float64     # seconds allowed to one run
    run_start::Float64      # `time()` at the start of the current run
    deadline::Float64       # absolute `time()` that no run may pass
end

"""
    ColGenWorkspace(decomp, config::ColGenConfig)

Convenience constructor that creates a workspace with an empty column
pool and empty artificial variable dictionaries.

A decomposition serves a single workspace: an `ArgumentError` is thrown if
`decomp` already has one.
"""
function ColGenWorkspace(decomp, config::ColGenConfig)
    return ColGenWorkspace(
        decomp,
        ColumnPool(),
        Dict{TaggedCI,Tuple{MOI.VariableIndex,MOI.VariableIndex}}(),
        Dict{TaggedCI,MOI.VariableIndex}(),
        Dict{TaggedCI,MOI.VariableIndex}(),
        config
    )
end

"""
    ColGenWorkspace(decomp, pool, eq, leq, geq, config::ColGenConfig)

Explicit constructor for callers that need to seed the workspace
with an existing column pool or artificial variables.

A decomposition serves a single workspace: an `ArgumentError` is thrown if
`decomp` already has one.
"""
function ColGenWorkspace(
    decomp, pool,
    eq_art_vars, leq_art_vars, geq_art_vars,
    config::ColGenConfig
)
    _claim_for_workspace!(decomp)
    return ColGenWorkspace(
        decomp, pool,
        eq_art_vars, leq_art_vars, geq_art_vars,
        nothing, nothing,
        ActiveBranchingConstraint[], ActiveRobustCut[],
        config.smoothing_alpha, config.max_cg_iterations,
        config.max_misprice_iterations,
        config.subgradient_iterations, SubgradientState(),
        config.time_limit, time(), Inf
    )
end

# Core accessors
is_minimization(ws::ColGenWorkspace) = is_minimization(ws.decomp)

max_cg_iterations(ws::ColGenWorkspace) = ws.max_cg_iterations

function set_max_cg_iterations!(ws::ColGenWorkspace, n::Int)
    ws.max_cg_iterations = n
    return
end

"""
    start_timer!(ws)

Mark the start of a column generation run: `config.time_limit` is
counted from here.
"""
function start_timer!(ws::ColGenWorkspace)
    ws.run_start = time()
    return
end

"""
    set_deadline!(ws, deadline)

Forbid every run to go on after the absolute time `deadline` (a
`time()` value; `Inf` for none). The branch-and-price search uses it
to bound the whole search.
"""
function set_deadline!(ws::ColGenWorkspace, deadline::Float64)
    ws.deadline = deadline
    return
end

function time_limit_reached(ws::ColGenWorkspace)
    return time() >= min(ws.run_start + ws.time_limit, ws.deadline)
end

function get_master(ws::ColGenWorkspace)
    cc_ids = TaggedCI[cid for (cid, _) in coupling_constraints(ws.decomp)]
    append!(cc_ids, _setup_convexity_ids(ws.decomp))
    return Master(
        master_model(ws.decomp),
        convexity_ub_pairs(ws.decomp),
        convexity_lb_pairs(ws.decomp),
        ws.eq_art_vars,
        ws.leq_art_vars,
        ws.geq_art_vars,
        cc_ids
    )
end

# The convexity rows of the subproblems with a setup variable. Its coefficients
# in them make it pay ν_lb + ν_ub in its reduced cost, as for a coupling row.
function _setup_convexity_ids(decomp)
    ids = TaggedCI[]
    for sp_id in subproblem_ids(decomp)
        if has_setup_variable(decomp, sp_id)
            push!(ids, convexity_lb_ci(decomp, sp_id), convexity_ub_ci(decomp, sp_id))
        end
    end
    return ids
end

function get_pricing_subprobs(ws::ColGenWorkspace)
    return Dict{PricingSubproblemId,Any}(
        sp_id => PricingSubproblem(sp_model(ws.decomp, sp_id))
        for sp_id in subproblem_ids(ws.decomp)
    )
end

get_reform(ws::ColGenWorkspace) = ws

function _dual_bound_dominated(ws, dual_bound, ip_bound)
    isnothing(ip_bound) && return false
    isnothing(dual_bound) && return false
    if is_minimization(ws)
        return dual_bound >= ip_bound - RC_IMPROVING_TOL
    else
        return dual_bound <= ip_bound + RC_IMPROVING_TOL
    end
end


# ────────────────────────────────────────────────────────────────────────────────────────
# PHASE / STAGE TYPES
# ────────────────────────────────────────────────────────────────────────────────────────

struct ColGenPhaseIterator
    subgradient_iterations::Int
end
struct ColGenStageIterator end

# Dual values from a subgradient method, without solving the master LP
struct SubgradientPhase
    max_iterations::Int
end

struct Phase0
    artificial_var_cost::Float64
    convexity_artificial_var_cost::Float64
    Phase0(ac=10000.0, cc=10000.0) = new(ac, cc)
end

struct Phase1 end   # Minimise sum of artificial variables (feasibility)
struct Phase2 end   # Optimise original objective, no artificial variables

const MasterLpPhase = Union{Phase0,Phase1,Phase2}   # the phases that solve the master LP
const CGPhase = Union{SubgradientPhase,MasterLpPhase}

struct ExactStage end
struct NoStabilization end

@enum ColGenStatus optimal master_infeasible subproblem_infeasible iteration_limit ip_pruned time_limit

# Only the first run uses the subgradient: the next ones (cut rounds, nodes,
# probes) start from the columns and the basis of the master LP.
function new_phase_iterator(ws::ColGenWorkspace)
    is_first_run = isempty(ws.subgradient.best_duals)
    return ColGenPhaseIterator(is_first_run ? ws.subgradient_iterations : 0)
end

function initial_phase(it::ColGenPhaseIterator)
    if it.subgradient_iterations > 0
        return SubgradientPhase(it.subgradient_iterations)
    end
    return Phase0()
end
new_stage_iterator(::ColGenWorkspace) = ColGenStageIterator()
initial_stage(::ColGenStageIterator) = ExactStage()

stop_colgen(::ColGenWorkspace, ::Nothing) = false
stop_colgen(ws::ColGenWorkspace, _) = time_limit_reached(ws)


# ────────────────────────────────────────────────────────────────────────────────────────
# SETUP REFORMULATION (phase 1 artificial variables + integrality relaxation)
# ────────────────────────────────────────────────────────────────────────────────────────

# Delete the artificial variables of the workspace from the master.
function _remove_artificial_vars!(ws::ColGenWorkspace)
    model = master_model(ws.decomp)
    for (_, (s_pos, s_neg)) in ws.eq_art_vars
        MOI.delete(model, s_pos)
        MOI.delete(model, s_neg)
    end
    for (_, s) in ws.leq_art_vars
        MOI.delete(model, s)
    end
    for (_, s) in ws.geq_art_vars
        MOI.delete(model, s)
    end
    empty!(ws.eq_art_vars)
    empty!(ws.leq_art_vars)
    empty!(ws.geq_art_vars)
    return nothing
end

function setup_reformulation!(ws::ColGenWorkspace, phase::Phase0)
    model = master_model(ws.decomp)
    _choose_simplex_from_basis!(model)
    # Artificial variables left by a previous run are replaced, not stacked.
    _remove_artificial_vars!(ws)
    sense = is_minimization(ws.decomp) ? 1 : -1
    cost = sense * phase.artificial_var_cost
    convexity_cost = sense * phase.convexity_artificial_var_cost

    # Artificial variables for coupling and branching constraints. Without one,
    # a branching constraint that no column of the pool satisfies makes the
    # master LP infeasible before pricing can generate the columns it needs.
    coupling_ids = (cstr_id for (cstr_id, _rhs) in coupling_constraints(ws.decomp))
    branching_ids = (bc.constraint_index for bc in ws.branching_constraints)
    for cstr_id in Iterators.flatten((coupling_ids, branching_ids))
        kind = cstr_id.kind
        if kind == SAF_EQ || kind == VI_EQ
            s_pos = add_variable!(model;
                lower_bound = 0.0,
                constraint_coeffs = Dict(cstr_id => 1.0),
                objective_coeff = cost,
                name = "s_pos[$(cstr_id.value)]"
            )
            s_neg = add_variable!(model;
                lower_bound = 0.0,
                constraint_coeffs = Dict(cstr_id => -1.0),
                objective_coeff = cost,
                name = "s_neg[$(cstr_id.value)]"
            )
            ws.eq_art_vars[cstr_id] = (s_pos, s_neg)
        elseif kind == SAF_GEQ || kind == VI_GEQ
            s_pos = add_variable!(model;
                lower_bound = 0.0,
                constraint_coeffs = Dict(cstr_id => 1.0),
                objective_coeff = cost,
                name = "s_geq[$(cstr_id.value)]"
            )
            ws.geq_art_vars[cstr_id] = s_pos
        else  # LEQ
            s_neg = add_variable!(model;
                lower_bound = 0.0,
                constraint_coeffs = Dict(cstr_id => -1.0),
                objective_coeff = cost,
                name = "s_leq[$(cstr_id.value)]"
            )
            ws.leq_art_vars[cstr_id] = s_neg
        end
    end

    # Artificial variables for convexity constraints (LessThan UB)
    for (sp_id, cstr_idx) in convexity_ub_pairs(ws.decomp)
        s_neg = add_variable!(model;
            lower_bound = 0.0,
            constraint_coeffs = Dict(cstr_idx => -1.0),
            objective_coeff = convexity_cost,
            name = "s_conv_ub[$(sp_id)]"
        )
        ws.leq_art_vars[cstr_idx] = s_neg
    end

    # Artificial variables for convexity constraints (GreaterThan LB)
    for (sp_id, cstr_idx) in convexity_lb_pairs(ws.decomp)
        s_pos = add_variable!(model;
            lower_bound = 0.0,
            constraint_coeffs = Dict(cstr_idx => 1.0),
            objective_coeff = convexity_cost,
            name = "s_conv_lb[$(sp_id)]"
        )
        ws.geq_art_vars[cstr_idx] = s_pos
    end

    # Relax integrality: delete Integer constraints
    integer_constraints = MOI.get(
        model,
        MOI.ListOfConstraintIndices{MOI.VariableIndex,MOI.Integer}()
    )
    for ci in integer_constraints
        MOI.delete(model, ci)
    end

    # Relax integrality: delete ZeroOne (binary) constraints, ensure [0,1] bounds
    binary_constraints = MOI.get(
        model,
        MOI.ListOfConstraintIndices{MOI.VariableIndex,MOI.ZeroOne}()
    )
    for ci in binary_constraints
        var_idx = MOI.get(model, MOI.ConstraintFunction(), ci)
        MOI.delete(model, ci)
        ub_ci = MOI.ConstraintIndex{MOI.VariableIndex,MOI.LessThan{Float64}}(var_idx.value)
        if !MOI.is_valid(model, ub_ci)
            MOI.add_constraint(model, var_idx, MOI.LessThan(1.0))
        end
        lb_ci = MOI.ConstraintIndex{MOI.VariableIndex,MOI.GreaterThan{Float64}}(var_idx.value)
        if !MOI.is_valid(model, lb_ci)
            MOI.add_constraint(model, var_idx, MOI.GreaterThan(0.0))
        end
    end

    return nothing
end

function setup_reformulation!(ws::ColGenWorkspace, ::Phase1)
    model = master_model(ws.decomp)
    obj_type = MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}()
    sense = is_minimization(ws.decomp) ? 1.0 : -1.0

    for (col_var, _) in columns(ws.pool)
        MOI.modify(model, obj_type, MOI.ScalarCoefficientChange(col_var, 0.0))
    end
    for pmv in pure_master_variables(ws.decomp)
        MOI.modify(model, obj_type, MOI.ScalarCoefficientChange(pmv.id, 0.0))
    end
    for (_, (s_pos, s_neg)) in ws.eq_art_vars
        MOI.modify(model, obj_type, MOI.ScalarCoefficientChange(s_pos, sense))
        MOI.modify(model, obj_type, MOI.ScalarCoefficientChange(s_neg, sense))
    end
    for (_, s) in ws.leq_art_vars
        MOI.modify(model, obj_type, MOI.ScalarCoefficientChange(s, sense))
    end
    for (_, s) in ws.geq_art_vars
        MOI.modify(model, obj_type, MOI.ScalarCoefficientChange(s, sense))
    end
    return nothing
end

function setup_reformulation!(ws::ColGenWorkspace, ::Phase2)
    _remove_artificial_vars!(ws)
    return nothing
end

teardown_reformulation!(::ColGenWorkspace, ::Union{Phase0,Phase2}) = nothing

# Phase 1 zeroed the original costs: restore them, whatever comes next —
# Phase 2, the end of the run, or the next run. The artificial variables keep
# their Phase 1 cost: the next Phase 0 or Phase 2 deletes them.
function teardown_reformulation!(ws::ColGenWorkspace, ::Phase1)
    model = master_model(ws.decomp)
    obj_type = MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}()

    # The pool also holds the columns inserted during Phase 1, at cost 0.
    for (col_var, rec) in columns(ws.pool)
        MOI.modify(model, obj_type, MOI.ScalarCoefficientChange(col_var, column_original_cost(rec)))
    end
    for pmv in pure_master_variables(ws.decomp)
        MOI.modify(model, obj_type,
            MOI.ScalarCoefficientChange(pmv.id, pure_master_cost(ws.decomp, pmv)))
    end
    return nothing
end


# ────────────────────────────────────────────────────────────────────────────────────────
# COLGEN ITERATION OUTPUT
# ────────────────────────────────────────────────────────────────────────────────────────

struct ColGenIterationOutput
    master_lp_obj::Union{Float64,Nothing}
    dual_bound::Union{Float64,Nothing}
    nb_columns_added::Int64
    # MasterDualSolution (defined in master_optimization.jl, included later)
    master_lp_dual_sol::Any
    master_ip_primal_sol::Union{Nothing,MasterIpPrimalSol}
    subproblem_infeasible::Bool
    master_lp_primal_sol::Union{Nothing,MasterPrimalSolution}
end

colgen_iteration_output_type(::ColGenWorkspace) = ColGenIterationOutput

stop_colgen_phase(::ColGenWorkspace, _, ::Nothing, _, _, _) = false

function stop_colgen_phase(
    ws::ColGenWorkspace,
    ::Union{Phase0,Phase2},
    colgen_iter_output::ColGenIterationOutput,
    incumbent_dual_bound,
    ip_primal_sol,
    iteration
)
    master_lp_obj = colgen_iter_output.master_lp_obj
    no_column_added = colgen_iter_output.nb_columns_added == 0
    iteration_limit = iteration > max_cg_iterations(ws)
    lp_gap_closed = (
        !isnothing(master_lp_obj) &&
        !isnothing(incumbent_dual_bound) &&
        abs(master_lp_obj - incumbent_dual_bound) < LP_GAP_TOL
    )
    ip_pruned = _dual_bound_dominated(
        ws, incumbent_dual_bound, ws.ip_primal_bound
    )
    return iteration_limit || no_column_added ||
           lp_gap_closed || ip_pruned || time_limit_reached(ws)
end

function stop_colgen_phase(
    ws::ColGenWorkspace,
    ::Phase1,
    colgen_iter_output::ColGenIterationOutput,
    incumbent_dual_bound,
    ip_primal_sol,
    iteration
)
    # Phase1 has no iteration limit — feasibility must reach true convergence,
    # unless the time runs out.
    master_lp_obj = colgen_iter_output.master_lp_obj
    no_column_added = colgen_iter_output.nb_columns_added == 0
    lp_gap_closed = (
        !isnothing(master_lp_obj) &&
        !isnothing(incumbent_dual_bound) &&
        abs(master_lp_obj - incumbent_dual_bound) < LP_GAP_TOL
    )
    return no_column_added || lp_gap_closed || time_limit_reached(ws)
end

function new_iteration_output(
    ::Type{<:ColGenIterationOutput},
    min_sense,
    mlp,
    db,
    nb_new_cols,
    new_cut_in_master,
    infeasible_master,
    unbounded_master,
    infeasible_subproblem,
    unbounded_subproblem,
    time_limit_reached,
    master_lp_primal_sol,
    master_ip_primal_sol,
    master_lp_dual_sol,
)
    return ColGenIterationOutput(
        mlp, db, nb_new_cols, master_lp_dual_sol, master_ip_primal_sol,
        infeasible_subproblem, master_lp_primal_sol
    )
end

get_dual_bound(output::ColGenIterationOutput) = output.dual_bound


# ────────────────────────────────────────────────────────────────────────────────────────
# COLGEN PHASE OUTPUT
# ────────────────────────────────────────────────────────────────────────────────────────

struct ColGenPhaseOutput
    master_lp_obj::Union{Nothing,Float64}
    incumbent_dual_bound::Union{Nothing,Float64}
    nb_iterations::Int
    has_artificial_vars::Bool   # condition A: art vars active in solution
    colgen_converged::Bool      # condition D: CG has converged
    subproblem_infeasible::Bool
    ip_pruned::Bool
    master_lp_primal_sol::Union{Nothing,MasterPrimalSolution}
end

colgen_phase_output_type(::ColGenWorkspace) = ColGenPhaseOutput

function has_artificial_vars_in_solution(ws::ColGenWorkspace, tol=RC_IMPROVING_TOL)::Bool
    model = master_model(ws.decomp)
    for (_, (s_pos, s_neg)) in ws.eq_art_vars
        MOI.get(model, MOI.VariablePrimal(), s_pos) > tol && return true
        MOI.get(model, MOI.VariablePrimal(), s_neg) > tol && return true
    end
    for (_, s) in ws.leq_art_vars
        MOI.get(model, MOI.VariablePrimal(), s) > tol && return true
    end
    for (_, s) in ws.geq_art_vars
        MOI.get(model, MOI.VariablePrimal(), s) > tol && return true
    end
    return false
end

function new_phase_output(
    ::Type{<:ColGenPhaseOutput},
    ws::ColGenWorkspace,
    min_sense,
    phase,
    stage,
    colgen_iter_output::ColGenIterationOutput,
    iteration,
    inc_dual_bound
)
    mlp = colgen_iter_output.master_lp_obj
    lp_gap_closed = (
        !isnothing(mlp) && !isnothing(inc_dual_bound) &&
        abs(mlp - inc_dual_bound) < LP_GAP_TOL
    )
    subprob_inf = colgen_iter_output.subproblem_infeasible
    converged   = lp_gap_closed || (colgen_iter_output.nb_columns_added == 0 && !subprob_inf)
    has_art = has_artificial_vars_in_solution(ws)
    ip_pruned_flag = _dual_bound_dominated(
        ws, inc_dual_bound, ws.ip_primal_bound
    )
    return ColGenPhaseOutput(
        mlp, inc_dual_bound, iteration, has_art, converged, subprob_inf,
        ip_pruned_flag, colgen_iter_output.master_lp_primal_sol
    )
end

function next_phase(::ColGenPhaseIterator, ::Phase0, o::ColGenPhaseOutput)
    o.subproblem_infeasible && return nothing
    o.has_artificial_vars   && return Phase1()
    o.colgen_converged      && return nothing
    return Phase2()
end

function next_phase(::ColGenPhaseIterator, ::Phase1, o::ColGenPhaseOutput)
    o.subproblem_infeasible  && return nothing
    !o.has_artificial_vars   && return Phase2()
    o.colgen_converged       && return nothing   # infeasible confirmed
    return Phase1()
end

function next_phase(::ColGenPhaseIterator, ::Phase2, o::ColGenPhaseOutput)
    o.subproblem_infeasible && return nothing
    o.has_artificial_vars   && error("Artificial variables detected in Phase2")
    o.colgen_converged      && return nothing
    return nothing   # iteration limit — stop rather than loop
end

function next_stage(::ColGenStageIterator, ::ExactStage, ::ColGenPhaseOutput)
    return ExactStage()
end


# ────────────────────────────────────────────────────────────────────────────────────────
# COLGEN OUTPUT
# ────────────────────────────────────────────────────────────────────────────────────────

struct ColGenOutput
    status::ColGenStatus
    master_lp_obj::Union{Nothing,Float64}
    incumbent_dual_bound::Union{Nothing,Float64}
    ip_incumbent::Union{Nothing,MasterIpPrimalSol}
    master_lp_primal_sol::Union{Nothing,MasterPrimalSolution}
end

"""
    master_lp_primal_values(output::ColGenOutput) -> Dict{MOI.VariableIndex,Float64}

Return the master variable values at the last master LP solve of the run.
Columns that pricing added after that solve are absent: their value is 0.
"""
function master_lp_primal_values(output::ColGenOutput)
    if isnothing(output.master_lp_primal_sol)
        error("No master LP solution: column generation ended with status $(output.status).")
    end
    return get_variable_values(output.master_lp_primal_sol)
end

colgen_output_type(::ColGenWorkspace) = ColGenOutput

function new_output(
    ::Type{ColGenOutput}, ws::ColGenWorkspace, p::ColGenPhaseOutput
)
    ip = ws.ip_incumbent
    if p.subproblem_infeasible
        return ColGenOutput(
            subproblem_infeasible, nothing, nothing, ip, nothing
        )
    elseif p.has_artificial_vars && p.colgen_converged
        return ColGenOutput(
            master_infeasible, nothing, nothing, ip, nothing
        )
    elseif p.ip_pruned
        return ColGenOutput(
            ip_pruned, p.master_lp_obj,
            p.incumbent_dual_bound, ip, p.master_lp_primal_sol
        )
    elseif p.colgen_converged
        # The last master LP was infeasible although artificial variables
        # relax it: a master constraint has none.
        if isnothing(p.master_lp_primal_sol)
            error("Column generation converged on an infeasible master LP: a master constraint has no artificial variable.")
        end
        return ColGenOutput(
            optimal, p.master_lp_obj,
            p.incumbent_dual_bound, ip, p.master_lp_primal_sol
        )
    elseif time_limit_reached(ws)
        return ColGenOutput(
            time_limit, p.master_lp_obj,
            p.incumbent_dual_bound, ip, p.master_lp_primal_sol
        )
    else
        return ColGenOutput(
            iteration_limit, p.master_lp_obj,
            p.incumbent_dual_bound, ip, p.master_lp_primal_sol
        )
    end
end


# ────────────────────────────────────────────────────────────────────────────────────────
# ITERATION LOGGING
# ────────────────────────────────────────────────────────────────────────────────────────

function after_colgen_iteration(
    ::ColGenWorkspace,
    ::MasterLpPhase,
    ::ExactStage,
    colgen_iterations::Int64,
    ::NoStabilization,
    colgen_iter_output::ColGenIterationOutput,
    incumbent_dual_bound,
    ip_primal_sol
)
    # do nothing
end

function is_better_dual_bound(ws::ColGenWorkspace, dual_bound::Float64, incumbent::Float64)
    sense = is_minimization(ws) ? 1 : -1
    return sense * dual_bound > sense * incumbent
end


# ────────────────────────────────────────────────────────────────────────────────────────
# RUN COLUMN GENERATION ENTRY POINTS
# ────────────────────────────────────────────────────────────────────────────────────────

"""
    run_col_gen(decomp, config::ColGenConfig) -> ColGenOutput

Public entry point. Builds a [`ColGenWorkspace`](@ref) from `decomp`
and `config`, then runs column generation.

A decomposition serves a single workspace: an `ArgumentError` is thrown if
`decomp` already has one.
"""
function run_col_gen(decomp, config::ColGenConfig)
    workspace = ColGenWorkspace(decomp, config)
    if config.silent
        return run_column_generation(workspace)
    end
    return run_column_generation(ColGenLoggerWorkspace(workspace))
end

"""
    run_column_generation(ws::ColGenWorkspace) -> ColGenOutput

Run the column generation algorithm on the given workspace.
"""
function run_column_generation(ws::ColGenWorkspace)
    start_timer!(ws)
    return ColGen.run!(ws, nothing)
end
