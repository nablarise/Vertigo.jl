# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

# The toy GAP of test_branch_and_price.jl (3 machines, 6 tasks, optimum 160
# by enumeration), plus an objective constant of 7, a slack `s[t]` of cost 100
# per task and an integer `n` of cost 5 that is at least the sum of the slacks.
# `sense_sign = -1` maximizes the opposite of the same cost.
function _build_gap_with_slacks(; sense_sign = 1)
    cost = Float64[
        10 12 13 14 15 17;
        21 22 23 24 25 28;
        31 32 33 34 35 36
    ]
    weight = [6, 4, 2]
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[k in 1:3, t in 1:6], Bin)
    @variable(model, 0 <= s[t in 1:6] <= 1)
    @variable(model, n >= 0, Int)
    @constraint(model, assign[t in 1:6], sum(x[k, t] for k in 1:3) + s[t] == 1)
    @constraint(model, count_slacks, n - sum(s) >= 0)
    @constraint(model, knapsack[k in 1:3], sum(weight[k] * x[k, t] for t in 1:6) <= 10)
    sense = sense_sign == 1 ? MOI.MIN_SENSE : MOI.MAX_SENSE
    @objective(model, sense, sense_sign * (sum(cost .* x) + 100 * sum(s) + 5 * n) + 7)
    decomp, _ = @dantzig_wolfe model begin
        x[k, _] => subproblem(k)
        s[_] => master()
        n => master()
        assign[_] => master()
        count_slacks => master()
        knapsack[k] => subproblem(k)
    end
    return model, decomp
end

# Task 1 on machine 1, tasks 2-3 on machine 2, tasks 4-6 on machine 3:
# 10 + 22 + 23 + 34 + 35 + 36 = 160.
function _optimal_gap_solution(model)
    x = model[:x]
    assignment = [(1, 1), (2, 2), (2, 3), (3, 4), (3, 5), (3, 6)]
    return Dict(x[k, t] => 1.0 for (k, t) in assignment)
end

# The optimal solution with task 1 left to its slack: 160 - 10 + 100 + 5 = 255.
function _gap_solution_with_slack(model)
    solution = _optimal_gap_solution(model)
    delete!(solution, model[:x][1, 1])
    solution[model[:s][1]] = 1.0
    solution[model[:n]] = 1.0
    return solution
end

# Three items of weight 5, bins of capacity 10 and cost 1.
function _build_bin_packing(nb_bins; lm = 0)
    K = identical(:bins, nb_bins; lm = lm)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[k in K, i in 1:3], Bin)
    @variable(model, y[k in K], Bin)
    @constraint(model, knapsack[k in K], sum(5 * x[k, i] for i in 1:3) <= 10 * y[k])
    @constraint(model, cover[i in 1:3], sum(x[k, i] for k in K) >= 1)
    @objective(model, Min, sum(y[k] for k in K))
    decomp, _ = @dantzig_wolfe model begin
        x[k, _] => subproblem(k)
        y[k] => subproblem(k)
        knapsack[k] => subproblem(k)
        cover[_] => master()
    end
    bin(items...) = Dict(y[K] => 1.0, (x[K, i] => 1.0 for i in items)...)
    return decomp, bin
end

function _run_bcp(decomp; kwargs...)
    config = BranchCutPriceConfig(; kwargs...)
    return run_branch_and_price(BranchCutPriceWorkspace(decomp, config))
end

function test_initial_solution()
    # With a time limit of 0, the incumbent can only be the initial solution.
    @testset "[external_solution] initial solution is the incumbent, not a proof" begin
        model, decomp = _build_gap_with_slacks()
        output = _run_bcp(
            decomp; initial_solution = _optimal_gap_solution(model), time_limit = 0.0
        )
        @test output.status == Vertigo.TIME_LIMIT
        @test output.incumbent.obj_value ≈ 167.0 atol=1e-6
        @test output.best_dual_bound == -Inf
    end

    @testset "[external_solution] pure master variables are costed" begin
        model, decomp = _build_gap_with_slacks()
        output = _run_bcp(
            decomp; initial_solution = _gap_solution_with_slack(model), time_limit = 0.0
        )
        @test output.status == Vertigo.TIME_LIMIT
        # 255 + 7
        @test output.incumbent.obj_value ≈ 262.0 atol=1e-6
    end

    @testset "[external_solution] optimal initial solution closes the root" begin
        model, decomp = _build_gap_with_slacks()
        output = _run_bcp(
            decomp; initial_solution = _optimal_gap_solution(model), rmp_heuristic = false
        )
        @test output.status == Vertigo.OPTIMAL
        @test output.incumbent.obj_value ≈ 167.0 atol=1e-6
        # 5 nodes without it.
        @test output.nodes_explored == 1
    end

    @testset "[external_solution] a better solution replaces the initial one" begin
        model, decomp = _build_gap_with_slacks()
        output = _run_bcp(decomp; initial_solution = _gap_solution_with_slack(model))
        @test output.status == Vertigo.OPTIMAL
        @test output.incumbent.obj_value ≈ 167.0 atol=1e-6
    end

    @testset "[external_solution] maximization, with the column generation logger" begin
        model, decomp = _build_gap_with_slacks(; sense_sign = -1)
        output = redirect_stdout(devnull) do
            _run_bcp(
                decomp; initial_solution = _optimal_gap_solution(model), cg_log_level = 1
            )
        end
        @test output.status == Vertigo.OPTIMAL
        # -160 + 7
        @test output.incumbent.obj_value ≈ -153.0 atol=1e-6
    end
end

function test_initial_solution_identical_copies()
    @testset "[external_solution] one Dict per copy, equal copies share a column" begin
        decomp, bin = _build_bin_packing(3)
        space = BranchCutPriceWorkspace(
            decomp,
            BranchCutPriceConfig(initial_solution = [bin(1, 2), bin(1, 2), bin(3)])
        )
        @test space.incumbent.obj_value ≈ 3.0 atol=1e-6
        multiplicities = last.(space.incumbent.non_zero_integral)
        @test sort(multiplicities) == [1, 2]
    end

    @testset "[external_solution] unused required copies are empty columns" begin
        decomp, bin = _build_bin_packing(4; lm = 3)
        space = BranchCutPriceWorkspace(
            decomp, BranchCutPriceConfig(initial_solution = [bin(1, 2), bin(3)])
        )
        @test space.incumbent.obj_value ≈ 2.0 atol=1e-6
        @test sum(last, space.incumbent.non_zero_integral) == 3
    end

    @testset "[external_solution] too many copies are rejected" begin
        decomp, bin = _build_bin_packing(1)
        config = BranchCutPriceConfig(initial_solution = [bin(1, 2), bin(3)])
        @test_throws "uses 2.0 copies" BranchCutPriceWorkspace(decomp, config)
    end
end

function test_initial_solution_infeasible()
    cases = [
        ("uncovered task", "assign",
            (model, sol) -> delete!(sol, model[:x][1, 1])),
        ("overloaded machine", "knapsack",
            (model, sol) -> sol[model[:x][1, 2]] = 1.0),
        ("fractional subproblem variable", "domain of variable x",
            (model, sol) -> sol[model[:x][1, 1]] = 0.5),
        ("fractional master variable", "master variable n",
            (model, sol) -> sol[model[:n]] = 0.5),
        ("master variable below its bound", "master variable n",
            (model, sol) -> sol[model[:n]] = -1.0),
    ]
    for (name, message, spoil!) in cases
        @testset "[external_solution] $name is rejected, master unchanged" begin
            model, decomp = _build_gap_with_slacks()
            solution = _optimal_gap_solution(model)
            spoil!(model, solution)
            nb_vars = MOI.get(master_model(decomp), MOI.NumberOfVariables())
            config = BranchCutPriceConfig(initial_solution = solution)
            @test_throws message BranchCutPriceWorkspace(decomp, config)
            @test MOI.get(master_model(decomp), MOI.NumberOfVariables()) == nb_vars
        end
    end

    @testset "[external_solution] unknown variable is rejected" begin
        _, decomp = _build_gap_with_slacks()
        config = BranchCutPriceConfig(initial_solution = Dict(:unknown => 1.0))
        @test_throws "not a variable of the decomposition" (
            BranchCutPriceWorkspace(decomp, config)
        )
    end
end

function test_primal_heuristic()
    @testset "[external_solution] the heuristic gives the incumbent" begin
        model, decomp = _build_gap_with_slacks()
        received = []
        function heuristic(x)
            push!(received, x)
            return _optimal_gap_solution(model)
        end
        output = _run_bcp(
            decomp; primal_heuristic = heuristic, rmp_heuristic = false, node_limit = 1
        )
        # The root bound is 167, but the root master LP solution is fractional.
        @test output.status == Vertigo.OPTIMAL
        @test output.incumbent.obj_value ≈ 167.0 atol=1e-6
        @test length(received) == 1
        @test keytype(received[1]) == VariableRef
    end

    @testset "[external_solution] a heuristic returning nothing changes nothing" begin
        _, decomp = _build_gap_with_slacks()
        output = _run_bcp(decomp; primal_heuristic = x -> nothing, rmp_heuristic = false)
        @test output.status == Vertigo.OPTIMAL
        @test output.incumbent.obj_value ≈ 167.0 atol=1e-6
    end
end

function test_external_solution()
    test_initial_solution()
    test_initial_solution_identical_copies()
    test_initial_solution_infeasible()
    test_primal_heuristic()
end
