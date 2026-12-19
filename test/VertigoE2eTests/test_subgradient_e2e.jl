# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

function _run_with_subgradient(ws, smoothing_alpha)
    inner = ws isa ColGenLoggerWorkspace ? ws.inner : ws
    inner.subgradient_iterations = 500
    inner.smoothing_alpha = smoothing_alpha
    return run_column_generation(inner), inner
end

function test_subgradient_reaches_master_lp_value()
    # The expected values are the root bounds that test_column_generation_e2e.jl
    # checks without the subgradient; a maximization is the negated problem.
    small2 = gap_small_feasible2()
    cases = [
        ("minimization", () -> build_gap_context(gap_small_feasible()), 63.0),
        ("fractional value", () -> build_gap_context(small2), 211 / 3),
        ("maximization", () -> build_gap_context_max(gap_maximization()), -211 / 3),
        ("identical machines", () -> build_gap_identical_context(gap_identical_machines()), 32.0),
        ("fixed cost", () -> build_gap_context_with_fixed_cost(gap_small_feasible(), 100.0), 163.0),
        ("pure master variables",
            () -> build_gap_with_penalty_context(GAPWithPenaltyInstance(small2, fill(10.0, 7))), 51.0),
        ("inequality row",
            () -> build_gap_with_penalty_card_context(
                GAPWithPenaltyCardInstance(small2, fill(5.0, 7), 3)), 37.0),
    ]
    for (name, build_ws, expected) in cases, smoothing_alpha in (0.0, 0.5)
        @testset "[subgradient] $name, smoothing $smoothing_alpha" begin
            output, ws = _run_with_subgradient(build_ws(), smoothing_alpha)
            @test output.status == optimal
            @test output.master_lp_obj ≈ expected atol=1e-4
            @test output.incumbent_dual_bound ≈ expected atol=1e-4
            # Its own bound is valid, and close to the optimum. `best_value`
            # is multiplied by the sense.
            sense = expected < 0 ? -1 : 1
            @test ws.subgradient.best_value <= sense * expected + 1e-6
            @test ws.subgradient.best_value >= 0.99 * sense * expected - 1e-6
        end
    end
end

# Two machines of capacity 6, each used at most once, with a setup variable of
# cost 2. A machine holds at most two tasks, so any column covers at most two of
# the four tasks: the master LP uses at least two columns, for a setup cost of
# 4. The cheapest assignment costs 3 + 2 + 4 + 3 = 12, and tasks {1, 3} and
# {2, 4} reach it.
function test_subgradient_setup_variable()
    machines = [identical(:machine_1, 1), identical(:machine_2, 1)]
    cost = Dict(zip(machines, ([3, 5, 4, 6], [4, 2, 7, 3])))
    weight = Dict(zip(machines, ([2, 3, 2, 3], [3, 2, 3, 2])))
    for smoothing_alpha in (0.0, 0.5)
        @testset "[subgradient] setup variables, smoothing $smoothing_alpha" begin
            model = Model(HiGHS.Optimizer)
            set_silent(model)
            @variable(model, x[k in machines, t in 1:4], Bin)
            @variable(model, u[k in machines], Bin)
            @constraint(model, assign[t in 1:4], sum(x[k, t] for k in machines) == 1)
            @constraint(model, knapsack[k in machines],
                sum(weight[k][t] * x[k, t] for t in 1:4) <= 6 * u[k])
            @objective(model, Min,
                sum(cost[k][t] * x[k, t] for k in machines, t in 1:4) +
                2 * sum(u[k] for k in machines))
            decomp, _ = @dantzig_wolfe model begin
                x[k, _] => subproblem(k)
                u[k] => setup(k)
                assign[_] => master()
                knapsack[k] => subproblem(k)
            end
            output, ws = _run_with_subgradient(
                ColGenWorkspace(decomp, ColGenConfig()), smoothing_alpha
            )
            @test output.status == optimal
            @test output.master_lp_obj ≈ 16.0 atol=1e-4
            @test output.incumbent_dual_bound ≈ 16.0 atol=1e-4
            @test ws.subgradient.best_value <= 16.0 + 1e-6
        end
    end
end

function test_subgradient_infeasible()
    @testset "[subgradient] infeasible master" begin
        output, _ = _run_with_subgradient(build_gap_context(gap_infeasible_master()), 0.0)
        @test output.status == master_infeasible
    end
end

function test_subgradient_prunes_on_ip_bound()
    @testset "[subgradient] prunes by bound without solving the master LP" begin
        # The cutoff 60 is below the LP value 70.33.
        ws = build_gap_context(gap_small_feasible2()).inner
        ws.ip_primal_bound = 60.0
        output, _ = _run_with_subgradient(ws, 0.0)
        @test output.status == ip_pruned
        @test isnothing(output.master_lp_obj)
        @test output.incumbent_dual_bound >= 60.0 - 1e-6
        @test output.incumbent_dual_bound <= 211 / 3 + 1e-6
    end
end

function test_subgradient_branch_and_price()
    @testset "[subgradient] branch-and-price with cuts" begin
        # Same instance and optimum as test_cut_col_gen_e2e.jl.
        inst = gap_fenchel_instance()
        space = BranchCutPriceWorkspace(
            build_gap_fenchel_decomp(inst),
            BranchCutPriceConfig(
                colgen=ColGenConfig(subgradient_iterations=500),
                separator=_make_fenchel_separator(inst),
                max_cut_rounds=20, min_gap_improvement=0.0, node_limit=50
            )
        )
        output = run_branch_and_price(space)
        @test output.status == Vertigo.OPTIMAL
        @test output.incumbent.obj_value ≈ 440.55 atol=1e-2
        @test output.best_dual_bound ≈ 440.55 atol=1e-2
    end
end

function test_subgradient_e2e()
    test_subgradient_reaches_master_lp_value()
    test_subgradient_setup_variable()
    test_subgradient_infeasible()
    test_subgradient_prunes_on_ip_bound()
    test_subgradient_branch_and_price()
end
