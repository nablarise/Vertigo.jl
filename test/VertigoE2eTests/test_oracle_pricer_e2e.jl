# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

# Every set of items that fits, as 0-1 vectors.
function _fitting_sets(weights, capacity)
    sets = [Float64.(digits(mask; base=2, pad=length(weights)))
        for mask in 0:(2^length(weights) - 1)]
    return filter(set -> sum(weights .* set) <= capacity, sets)
end

# Price by enumeration.
function _best_of(sets, query)
    value(set) = sum(query.costs .* set)
    best = query.sense == MOI.MIN_SENSE ? argmin(value, sets) : argmax(value, sets)
    return OracleAnswer([best], value(best))
end

function _gap_with_oracles(inst, sense)
    K, T = 1:inst.n_machines, 1:inst.n_tasks
    model = Model(HiGHS.Optimizer)
    @variable(model, x[k in K, t in T], Bin)
    @constraint(model, assign[t in T], sum(x[k, t] for k in K) == 1)
    @objective(model, sense, sum(inst.cost[k, t] * x[k, t] for k in K, t in T))
    # The capacity is in no constraint: the pricing functions enforce it.
    decomp, _ = @dantzig_wolfe model begin
        x[k, _] => subproblem(k)
        assign[_] => master()
    end
    for k in K
        sets = _fitting_sets(inst.weight[k, :], inst.capacity[k])
        set_pricer!(query -> _best_of(sets, query), decomp, [x[k, t] for t in T])
    end
    return decomp
end

function test_oracle_pricer_gap()
    # Root bounds and optimal values given with the instances in
    # test_column_generation_e2e.jl; a maximization is the negated problem.
    cases = [
        ("minimization", gap_small_feasible(), MIN_SENSE, 63.0, 63.0),
        ("fractional root", gap_small_feasible2(), MIN_SENSE, 211 / 3, 75.0),
        ("maximization", gap_maximization(), MAX_SENSE, -211 / 3, -75.0),
    ]
    for (name, inst, sense, root, optimum) in cases, smoothing_alpha in (0.0, 0.5)
        @testset "[oracle_pricer] GAP $name, smoothing $smoothing_alpha" begin
            config = BranchCutPriceConfig(colgen=ColGenConfig(; smoothing_alpha))
            output = run_branch_and_price(
                BranchCutPriceWorkspace(_gap_with_oracles(inst, sense), config)
            )
            @test output.status == Vertigo.OPTIMAL
            @test output.root_lp_value ≈ root atol=1e-4
            @test output.incumbent.obj_value ≈ optimum atol=1e-4
            @test output.best_dual_bound ≈ optimum atol=1e-4
        end
    end
end

# Items of weights 4, 5, 3, 6 in bins of capacity 9, at least `lm` bins used.
# The function returns only bins of negative reduced cost, which it can tell
# because the cost of the setup variable y holds the convexity duals.
function _bin_packing_with_threshold(lm)
    K = identical(:bins, 4; lm)
    model = Model(HiGHS.Optimizer)
    @variable(model, x[k in K, i in 1:4], Bin)
    @variable(model, y[k in K], Bin)
    @constraint(model, cover[i in 1:4], sum(x[k, i] for k in K) >= 1)
    @objective(model, Min, sum(y[k] for k in K))
    decomp, _ = @dantzig_wolfe model begin
        x[k, _] => subproblem(k)
        y[k] => setup(k)
        cover[_] => master()
    end

    bins = [[set; 1.0] for set in _fitting_sets([4, 5, 3, 6], 9)]
    threshold = -1e-6
    nb_empty_answers = Ref(0)
    set_pricer!(decomp, [[x[K, i] for i in 1:4]; y[K]]) do query
        answer = _best_of(bins, query)
        if answer.bound < threshold
            return answer
        end
        nb_empty_answers[] += 1
        return OracleAnswer([], threshold)
    end
    return decomp, nb_empty_answers
end

function test_oracle_pricer_threshold()
    # Total weight 18: two bins, {4, 5} and {3, 6}, are full. With lm = 3 a third
    # bin must be used. The lower multiplicities 0 and 3 weigh an empty answer
    # differently in the pseudo dual bound.
    for (lm, optimum) in [(0, 2.0), (3, 3.0)], smoothing_alpha in (0.0, 0.5)
        @testset "[oracle_pricer] threshold, lm = $lm, smoothing $smoothing_alpha" begin
            decomp, nb_empty_answers = _bin_packing_with_threshold(lm)
            config = BranchCutPriceConfig(colgen=ColGenConfig(; smoothing_alpha))
            output = run_branch_and_price(BranchCutPriceWorkspace(decomp, config))
            @test output.status == Vertigo.OPTIMAL
            @test output.incumbent.obj_value ≈ optimum atol=1e-4
            @test output.best_dual_bound ≈ optimum atol=1e-4
            @test nb_empty_answers[] > 0
        end
    end
end

# gap_small_feasible with pricing functions that give a bound in the first
# `nb_bounds` calls only. The first `nb_lazy_calls` calls return
# `lazy_solutions`, the others the best solution.
function _gap_without_bounds(nb_lazy_calls, lazy_solutions; nb_bounds=0)
    inst = gap_small_feasible()
    model = Model(HiGHS.Optimizer)
    @variable(model, x[k in 1:2, t in 1:7], Bin)
    @constraint(model, assign[t in 1:7], sum(x[k, t] for k in 1:2) == 1)
    @objective(model, Min, sum(inst.cost[k, t] * x[k, t] for k in 1:2, t in 1:7))
    decomp, _ = @dantzig_wolfe model begin
        x[k, _] => subproblem(k)
        assign[_] => master()
    end
    nb_calls = Ref(0)
    for k in 1:2
        sets = _fitting_sets(inst.weight[k, :], inst.capacity[k])
        set_pricer!(decomp, [x[k, t] for t in 1:7]) do query
            nb_calls[] += 1
            if nb_calls[] <= nb_lazy_calls
                return OracleAnswer(lazy_solutions, -Inf)
            end
            answer = _best_of(sets, query)
            return nb_calls[] <= nb_bounds ? answer : OracleAnswer(answer.solutions, -Inf)
        end
    end
    return decomp
end

function test_oracle_pricer_without_bound()
    # The problem is feasible: stopping without a proof would report it infeasible.
    for (name, solutions) in [("no solution", Vector{Float64}[]), ("a useless one", [zeros(7)])]
        @testset "[oracle_pricer] no bound and $name is not a convergence" begin
            decomp = _gap_without_bounds(typemax(Int), solutions)
            @test_throws "returned no bound" run_col_gen(decomp, ColGenConfig(silent=true))
        end

        @testset "[oracle_pricer] no bound and $name, while another improves" begin
            # Only the first call is lazy: the other subproblem gives a column, so
            # column generation goes on, until no column improves.
            decomp = _gap_without_bounds(1, solutions)
            ws = ColGenWorkspace(decomp, ColGenConfig(silent=true))
            @test_throws "returned no bound" run_column_generation(ws)
            @test length(columns(ws.pool)) > 1
        end
    end

    @testset "[oracle_pricer] the subgradient phase needs a bound" begin
        # The first iteration finds no improving column, so it needs its two bounds.
        decomp = _gap_without_bounds(0, Vector{Float64}[]; nb_bounds=2)
        config = ColGenConfig(silent=true, subgradient_iterations=20)
        @test_throws "needs a finite bound" run_col_gen(decomp, config)
    end
end

function test_oracle_pricer_e2e()
    test_oracle_pricer_gap()
    test_oracle_pricer_threshold()
    test_oracle_pricer_without_bound()
end
