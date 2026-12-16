# Copyright (c) 2025 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

struct ReducedCosts
    values::Dict{PricingSubproblemId,Dict{MOI.VariableIndex,Float64}}
end

"""
    SortedDualVector

Sorted vector of (TaggedCI, Float64) pairs built once per CG iteration
from the master dual solution. Enables merge-based reduced cost
computation with sorted coupling entries.
"""
struct SortedDualVector
    entries::Vector{Tuple{TaggedCI,Float64}}
end

function _build_sorted_duals(mast_dual_sol::MasterDualSolution)
    cc_ids = mast_dual_sol.coupling_constraint_ids
    result = Vector{Tuple{TaggedCI,Float64}}(undef, length(cc_ids))
    for (i, tagged) in enumerate(cc_ids)
        result[i] = (tagged, _dual_value(mast_dual_sol, tagged))
    end
    sort!(result; by = first)
    return SortedDualVector(result)
end

_row_of(row::TaggedCI) = row
_row_of(entry::Tuple{TaggedCI,Float64}) = first(entry)

"""
    _merge_dual_contrib(coupling_view, sorted_duals) -> Float64

Two-pointer merge of sorted coupling entries against sorted dual vector. It
starts at the first entry: most columns touch few of the rows.
Both sides must be sorted by TaggedCI. Returns Σ aᵢⱼ·πᵢ.
"""
function _merge_dual_contrib(
    coupling_view::AbstractVector{CouplingEntry},
    sorted_duals::SortedDualVector
)
    contrib = 0.0
    duals = sorted_duals.entries
    if isempty(coupling_view)
        return contrib
    end
    j = searchsortedfirst(duals, first(coupling_view).constraint_id; by = _row_of)
    m = length(duals)
    for entry in coupling_view
        cid = entry.constraint_id
        while j <= m && duals[j][1] < cid
            j += 1
        end
        if j <= m && duals[j][1] == cid
            contrib += entry.coefficient * duals[j][2]
        end
    end
    return contrib
end

"""
    _dual_value(dual_sol, cstr_idx) -> Float64

Extract dual value for a specific constraint index from a MasterDualSolution.
Returns 0.0 if the constraint type or index is not present.
"""
function _dual_value(dual_sol::MasterDualSolution, idx::TaggedCI)
    return get(dual_sol.sol.constraint_duals, idx, 0.0)
end

"""
    _original_var_duals(ws, mast_dual_sol) -> Dict{X,Float64}

What the active branching constraints and robust cuts take from the reduced
cost of each original variable: the sum of their duals times its coefficients.
"""
function _original_var_duals(
    ws::ColGenWorkspace{<:DWReformulation{X}}, mast_dual_sol::MasterDualSolution
) where {X}
    duals = Dict{X,Float64}()
    for bc in ws.branching_constraints
        σ = _dual_value(mast_dual_sol, bc.constraint_index)
        if !iszero(σ)
            duals[bc.orig_var] = get(duals, bc.orig_var, 0.0) + σ
        end
    end
    for cut in ws.robust_cuts
        σ = _dual_value(mast_dual_sol, cut.constraint_index)
        if !iszero(σ)
            for (orig_var, coefficient) in cut.coefficients
                duals[orig_var] = get(duals, orig_var, 0.0) + coefficient * σ
            end
        end
    end
    return duals
end

# Hot path: both dual containers are built once, shared across subproblems.
function _compute_sp_reduced_costs(
    ws::ColGenWorkspace, sorted_duals::SortedDualVector,
    original_var_duals::Dict, sp_id; ignore_original_cost=false
)
    decomp = ws.decomp
    sp_rc = Dict{MOI.VariableIndex,Float64}()
    for sp_var in subproblem_variables(decomp, sp_id)
        rc = ignore_original_cost ? 0.0 : original_cost(decomp, sp_id, sp_var)
        rc -= _merge_dual_contrib(
            coupling_coefficients(decomp, sp_id, sp_var), sorted_duals
        )
        # TODO: adjust reduced costs for non-robust cut duals
        if !isempty(original_var_duals)
            orig_var = mapped_original_var(decomp, sp_id, sp_var)
            rc -= get(original_var_duals, orig_var, 0.0)
        end
        sp_rc[sp_var] = rc
    end
    return sp_rc
end

# Fallback: builds the dual containers per call (used by dw_stabilization.jl).
function _compute_sp_reduced_costs(
    ws::ColGenWorkspace, mast_dual_sol::MasterDualSolution, sp_id;
    ignore_original_cost=false
)
    return _compute_sp_reduced_costs(
        ws, _build_sorted_duals(mast_dual_sol), _original_var_duals(ws, mast_dual_sol),
        sp_id; ignore_original_cost=ignore_original_cost
    )
end

function compute_reduced_costs!(
    ws::ColGenWorkspace, ::Union{Phase0,Phase2},
    mast_dual_sol::MasterDualSolution
)
    sorted_duals = _build_sorted_duals(mast_dual_sol)
    original_var_duals = _original_var_duals(ws, mast_dual_sol)
    return ReducedCosts(Dict(
        sp_id => _compute_sp_reduced_costs(
            ws, sorted_duals, original_var_duals, sp_id
        )
        for sp_id in subproblem_ids(ws.decomp)
    ))
end

function compute_reduced_costs!(
    ws::ColGenWorkspace, ::Phase1, mast_dual_sol::MasterDualSolution
)
    sorted_duals = _build_sorted_duals(mast_dual_sol)
    original_var_duals = _original_var_duals(ws, mast_dual_sol)
    return ReducedCosts(Dict(
        sp_id => _compute_sp_reduced_costs(
            ws, sorted_duals, original_var_duals, sp_id; ignore_original_cost=true
        )
        for sp_id in subproblem_ids(ws.decomp)
    ))
end

"""
    update_reduced_costs!(ws, phase, red_costs)

Replace the objective of each pricing subproblem by `Σⱼ rc(zⱼ)·zⱼ`.

A custom pricer receives its reduced costs through this single call, so it
implements `MOI.set` for `MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}`.
"""
function update_reduced_costs!(ws::ColGenWorkspace, ::CGPhase, red_costs::ReducedCosts)
    for (sp_id, sp_rc) in red_costs.values
        # One `MOI.modify` per variable would search the whole objective each time.
        terms = [MOI.ScalarAffineTerm(rc_value, var) for (var, rc_value) in sp_rc]
        MOI.set(
            sp_model(ws.decomp, sp_id),
            MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(),
            MOI.ScalarAffineFunction(terms, 0.0)
        )
    end
    return nothing
end

compute_sp_init_db(ws::ColGenWorkspace, _) = is_minimization(ws) ? -Inf : Inf
compute_sp_init_pb(ws::ColGenWorkspace, _) = is_minimization(ws) ? Inf : -Inf
