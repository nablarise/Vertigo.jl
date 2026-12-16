# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

using Vertigo.ColGen: ActiveBranchingConstraint, ActiveRobustCut, ReducedCosts,
    _build_sorted_duals, _compute_sp_reduced_costs, _merge_dual_contrib,
    compute_reduced_costs!, update_reduced_costs!
using Vertigo.Reformulation: CouplingEntry

_equality_row(i) = TaggedCI(i, Vertigo.Reformulation.SAF_EQ)
_leq_row(i) = TaggedCI(i, Vertigo.Reformulation.SAF_LEQ)

function test_reduced_costs_merge()
    @testset "[reduced_costs] coupling entries find their dual" begin
        rows = _equality_row.([2, 4, 6, 9])
        duals = _build_sorted_duals(_make_dual_sol(
            0.0, Dict(zip(rows, [1.0, 10.0, 100.0, 1000.0])); cc_ids=reverse(rows)
        ))
        # (rows of the entries, Σ dual with every coefficient at 2)
        cases = [
            ([2], 2.0), ([9], 2000.0), ([4, 9], 2020.0), ([2, 4, 6, 9], 2222.0),
            ([1, 5, 10], 0.0), ([1, 4, 5, 6], 220.0), (Int[], 0.0)
        ]
        for (entry_rows, expected) in cases
            entries = [CouplingEntry(_equality_row(i), 2.0) for i in entry_rows]
            @test _merge_dual_contrib(entries, duals) ≈ expected atol=1e-10
        end
    end
end

function test_reduced_costs_cuts_and_branching()
    @testset "[reduced_costs] duals of cuts and branching constraints" begin
        # One machine, costs 10, 20 and 30. No dual on the assignment rows.
        inst = GAPInstance(1, 3, [10.0 20.0 30.0], [1.0 1.0 1.0], [3.0])
        ws = ColGenWorkspace(build_gap_decomp(inst), ColGenConfig())
        cut, zero_dual_cut, second_cut, branching = _leq_row.(901:904)
        X = Tuple{Int,Int}
        push!(ws.robust_cuts, ActiveRobustCut{X}(cut, Dict((1, 1) => 2.0, (1, 2) => 1.0)))
        push!(ws.robust_cuts, ActiveRobustCut{X}(zero_dual_cut, Dict((1, 1) => 7.0)))
        push!(ws.robust_cuts, ActiveRobustCut{X}(second_cut, Dict((1, 1) => 1.0)))
        push!(ws.branching_constraints, ActiveBranchingConstraint{X}(branching, (1, 1)))
        dual_sol = _make_dual_sol(0.0, Dict(
            cut => -3.0, zero_dual_cut => 0.0, second_cut => -0.5, branching => -4.0
        ))

        # Task 1: 10 + 2·3 + 1·0.5 + 4. Task 2: 20 + 1·3. Task 3 is in no row.
        sp_id = PricingSubproblemId(1)
        variables = Vertigo.Reformulation.subproblem_variables(ws.decomp, sp_id)
        expected = Dict(zip(sort(collect(variables); by=v -> v.value), [20.5, 23.0, 30.0]))
        shared = compute_reduced_costs!(ws, Phase0(), dual_sol).values[sp_id]
        alone = _compute_sp_reduced_costs(ws, dual_sol, sp_id)
        for (var, reduced_cost) in expected
            @test shared[var] ≈ reduced_cost atol=1e-10
            @test alone[var] ≈ reduced_cost atol=1e-10
        end
    end
end

# A custom pricer stands in for the subproblem model. `MOI.modify` is all it
# has to implement to receive the reduced costs.
struct _CostRecorder
    costs::Dict{MOI.VariableIndex,Float64}
end

function MOI.modify(
    recorder::_CostRecorder,
    ::MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}},
    change::MOI.ScalarCoefficientChange{Float64}
)
    recorder.costs[change.variable] = change.new_coefficient
    return nothing
end

function test_reduced_costs_update_custom_pricer()
    @testset "[reduced_costs] a custom pricer receives them by MOI.modify" begin
        inst = GAPInstance(1, 2, [10.0 20.0], [1.0 1.0], [2.0])
        ws = ColGenWorkspace(build_gap_decomp(inst), ColGenConfig())
        sp_id = PricingSubproblemId(1)
        recorder = _CostRecorder(Dict{MOI.VariableIndex,Float64}())
        sp_models(ws.decomp)[sp_id] = recorder
        reduced_costs = Dict(MOI.VariableIndex(1) => -1.5, MOI.VariableIndex(2) => 0.0)

        update_reduced_costs!(ws, Phase0(), ReducedCosts(Dict(sp_id => reduced_costs)))

        @test recorder.costs == reduced_costs
    end
end

function test_reduced_costs()
    test_reduced_costs_merge()
    test_reduced_costs_cuts_and_branching()
    test_reduced_costs_update_custom_pricer()
end
