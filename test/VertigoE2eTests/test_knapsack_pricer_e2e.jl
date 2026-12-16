# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

function _use_knapsack_pricers!(decomp)
    for sp_id in subproblem_ids(decomp)
        set_pricer!(decomp, sp_id, KnapsackPricer(decomp, sp_id))
    end
    return decomp
end

function test_knapsack_pricer_reaches_master_lp_value()
    # The expected values are the root bounds that test_column_generation_e2e.jl
    # checks with solver pricing; a maximization is the negated problem.
    cases = [
        ("minimization", build_gap_context, gap_small_feasible(), 63.0),
        ("fractional value", build_gap_context, gap_small_feasible2(), 211 / 3),
        ("maximization", build_gap_context_max, gap_maximization(), -211 / 3),
        ("identical machines", build_gap_identical_context, gap_identical_machines(), 32.0),
    ]
    for (name, build_ws, inst, expected) in cases, smoothing_alpha in (0.0, 0.5)
        @testset "[knapsack_pricer] $name, smoothing $smoothing_alpha" begin
            decomp = _use_knapsack_pricers!(build_ws(inst).inner.decomp)
            ws = ColGenWorkspace(decomp, ColGenConfig(; smoothing_alpha))
            output = run_column_generation(ws)
            @test output.status == optimal
            @test output.master_lp_obj ≈ expected atol=1e-4
            @test output.incumbent_dual_bound ≈ expected atol=1e-4
        end
    end
end

function test_knapsack_pricer_branch_and_price()
    # Optimal values of test_branch_and_price_e2e.jl.
    for (class, agents, jobs, optimal_value) in GAP_A_BP_INSTANCES
        @testset "[knapsack_pricer] branch-and-price $class $agents×$jobs" begin
            inst = parse_gap_file(get_gap_instance_path(class, agents, jobs))
            space = BranchCutPriceWorkspace(
                _use_knapsack_pricers!(build_gap_decomp(inst)),
                BranchCutPriceConfig(
                    colgen=ColGenConfig(smoothing_alpha=0.5),
                    node_limit=5_000
                )
            )
            output = run_branch_and_price(space)
            @test output.status == Vertigo.OPTIMAL
            @test output.incumbent.obj_value ≈ optimal_value atol=1e-4
            @test output.best_dual_bound ≈ optimal_value atol=1e-4
        end
    end
end

function test_knapsack_pricer_e2e()
    test_knapsack_pricer_reaches_master_lp_value()
    test_knapsack_pricer_branch_and_price()
end
