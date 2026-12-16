# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

using Vertigo.ColGen: PricingSubproblem, ExactStage, get_pricing_subprob_optimizer,
    optimize_pricing_problem!
using Vertigo.Reformulation: mapped_subproblem_var

# Two subproblems, x[1, :] and x[2, :], and a pure master variable w.
function _oracle_instance(; sense = MIN_SENSE)
    model = Model()
    @variable(model, x[k in 1:2, j in 1:3], Bin)
    @variable(model, 0 <= w <= 1)
    @constraint(model, cover[j in 1:3], sum(x[k, j] for k in 1:2) + w >= 1)
    @objective(model, sense, sum(x) + w)
    decomp, sp_map = @dantzig_wolfe model begin
        x[k, _] => subproblem(k)
        w => master()
        cover[_] => master()
    end
    return decomp, sp_map, x, w
end

# Write the reduced costs of subproblem 1 as column generation does.
function _set_costs!(decomp, sp_id, x, costs)
    terms = [
        MOI.ScalarAffineTerm(costs[j], last(mapped_subproblem_var(decomp, x[1, j])))
        for j in 1:3
    ]
    MOI.set(
        sp_model(decomp, sp_id),
        MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(),
        MOI.ScalarAffineFunction(terms, 0.0)
    )
end

# Price subproblem 1 as the column generation loop does. The oracle pricer does
# not read the dual solution.
function _price(decomp, sp_id)
    ws = ColGenWorkspace(decomp, ColGenConfig())
    sp = PricingSubproblem(sp_model(decomp, sp_id))
    optimizer = get_pricing_subprob_optimizer(ExactStage(), sp)
    return optimize_pricing_problem!(ws, sp_id, sp, optimizer, nothing, false)
end

# Price with a function that always returns `answer`, at costs x[1, j] => costs[j].
function _price_answer(answer; sense = MIN_SENSE, costs = [2.0, -3.0, 5.0])
    decomp, sp_map, x, _ = _oracle_instance(; sense)
    set_pricer!(query -> answer, decomp, [x[1, j] for j in 1:3])
    _set_costs!(decomp, sp_map[1], x, costs)
    return _price(decomp, sp_map[1])
end

function test_oracle_pricer_query()
    for (name, sense) in [("minimization", MIN_SENSE), ("maximization", MAX_SENSE)]
        @testset "[oracle_pricer] costs follow the order of the variables, $name" begin
            decomp, sp_map, x, _ = _oracle_instance(; sense)
            queries = OracleQuery[]
            set_pricer!(decomp, [x[1, 3], x[1, 1], x[1, 2]]) do query
                push!(queries, query)
                return OracleAnswer([[1.0, 0.0, 2.0]], 0.0)
            end
            # Costs of an earlier iteration are replaced.
            _set_costs!(decomp, sp_map[1], x, [1.0, 1.0, 1.0])
            _set_costs!(decomp, sp_map[1], x, [10.0, 20.0, 30.0])
            column = only(_price(decomp, sp_map[1]).primal_sols).solution

            @test only(queries).costs == [30.0, 10.0, 20.0]
            @test only(queries).sense == sense
            # x[1, 3] = 1 and x[1, 2] = 2: 30 + 2 × 20.
            @test column.obj_value ≈ 70.0 atol=1e-10
            sp_var(j) = last(mapped_subproblem_var(decomp, x[1, j]))
            @test Dict(nonzero_entries(column)) == Dict(sp_var(2) => 2.0, sp_var(3) => 1.0)
        end
    end

    @testset "[oracle_pricer] changing the costs of a query has no effect" begin
        decomp, sp_map, x, _ = _oracle_instance()
        set_pricer!(decomp, [x[1, j] for j in 1:3]) do query
            fill!(query.costs, 100.0)
            return OracleAnswer([[1.0, 0.0, 0.0]], 0.0)
        end
        _set_costs!(decomp, sp_map[1], x, [4.0, 0.0, 0.0])
        @test _price(decomp, sp_map[1]).primal_bound ≈ 4.0 atol=1e-10
    end
end

function test_oracle_pricer_answer()
    # Costs (2, -3, 5): the solutions are worth -3 and 4.
    solutions = [[0.0, 1.0, 0.0], [1.0, 1.0, 1.0]]
    for (name, sense, best, unknown) in
            [("minimization", MIN_SENSE, -3.0, -Inf), ("maximization", MAX_SENSE, 4.0, Inf)]
        @testset "[oracle_pricer] several solutions, $name" begin
            result = _price_answer(OracleAnswer(solutions, unknown); sense)
            @test !result.is_infeasible
            @test length(result.primal_sols) == 2
            @test result.primal_bound ≈ best atol=1e-10
            @test result.dual_bound == unknown
        end

        @testset "[oracle_pricer] no solution but a bound, $name" begin
            result = _price_answer(OracleAnswer([], -1.5); sense)
            @test !result.is_infeasible
            @test isempty(result.primal_sols)
            # An infinite primal bound would make the pseudo dual bound NaN.
            @test result.primal_bound == -1.5
            @test result.dual_bound == -1.5
        end

        @testset "[oracle_pricer] infeasible, $name" begin
            @test _price_answer(OracleAnswer([], -unknown); sense).is_infeasible
        end

        @testset "[oracle_pricer] neither a solution nor a bound, $name" begin
            result = _price_answer(OracleAnswer([], unknown); sense)
            @test !result.is_infeasible
            @test isempty(result.primal_sols)
            @test result.dual_bound == unknown
        end
    end

    @testset "[oracle_pricer] solution of the wrong length" begin
        @test_throws DimensionMismatch _price_answer(OracleAnswer([[1.0, 0.0]], 0.0))
    end
end

function test_oracle_pricer_set_pricer()
    @testset "[set_pricer!] replaces the model of one subproblem only" begin
        decomp, sp_map, x, _ = _oracle_instance()
        other = sp_model(decomp, sp_map[2])
        before = sp_model(decomp, sp_map[1])
        set_pricer!(identity, decomp, [x[1, j] for j in 1:3])
        @test sp_model(decomp, sp_map[1]) !== before
        @test sp_model(decomp, sp_map[2]) === other
    end

    @testset "[set_pricer!] takes a pricer and a subproblem id" begin
        decomp, sp_map, _, _ = _oracle_instance()
        set_pricer!(decomp, sp_map[2], :pricer)
        @test sp_model(decomp, sp_map[2]) === :pricer
        @test_throws ArgumentError set_pricer!(decomp, PricingSubproblemId(3), :pricer)
    end

    refused = [
        ("no variable", (x, w) -> VariableRef[], "belong to 0"),
        ("two subproblems", (x, w) -> vec(x), "belong to 2"),
        ("master variable", (x, w) -> [x[1, 1], x[1, 2], x[1, 3], w], "w is not"),
        ("repeated variable", (x, w) -> x[1, [1, 2, 3, 3]], "listed twice"),
        ("missing variable", (x, w) -> x[1, 1:2], "missing: x[1,3]"),
    ]
    for (name, select, message) in refused
        @testset "[set_pricer!] refuses: $name" begin
            decomp, sp_map, x, w = _oracle_instance()
            before = sp_model(decomp, sp_map[1])
            error = try
                set_pricer!(identity, decomp, select(x, w))
            catch e
                e
            end
            @test error isa ArgumentError
            @test occursin(message, sprint(showerror, error))
            @test sp_model(decomp, sp_map[1]) === before
        end
    end
end

function test_oracle_pricer()
    test_oracle_pricer_query()
    test_oracle_pricer_answer()
    test_oracle_pricer_set_pricer()
end
