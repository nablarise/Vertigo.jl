# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

using Vertigo.Pricers: solve_knapsack, _knapsack_row

# Reference: every subset of the items.
function _best_subset_profit(profits, weights, capacity)
    best = 0.0
    for mask in 0:(2^length(profits) - 1)
        items = [i for i in eachindex(profits) if (mask >> (i - 1)) & 1 == 1]
        if sum(weights[items]; init=0) <= capacity
            best = max(best, sum(profits[items]; init=0.0))
        end
    end
    return best
end

function test_knapsack_pricer_solve()
    # (name, profits, weights, capacity, best items), solved by hand.
    cases = [
        ("best is not the densest item", [6.0, 5.0, 5.0], [3, 2, 2], 4, [2, 3]),
        ("everything fits", [1.0, 2.0], [1, 1], 5, [1, 2]),
        ("no profit", [-1.0, 0.0], [1, 1], 5, Int[]),
        ("item heavier than the capacity", [9.0, 1.0], [7, 2], 4, [2]),
        ("item without weight", [0.5, 3.0], [0, 4], 3, [1]),
        ("capacity 0", [4.0], [1], 0, Int[]),
        ("no item", Float64[], Int[], 3, Int[]),
    ]
    for (name, profits, weights, capacity, expected) in cases
        @testset "[knapsack_pricer] $name" begin
            profit, items = solve_knapsack(profits, weights, capacity)
            @test sort(items) == expected
            @test profit ≈ sum(profits[expected]; init=0.0) atol=1e-10
        end
    end

    @testset "[knapsack_pricer] same optimum as the enumeration of all subsets" begin
        # Property: the profit is the best of all subsets, and the items
        # returned have that profit and fit. Seed 1, 300 random knapsacks,
        # half of them with profits close to the weights, the hard case.
        rng = Random.MersenneTwister(1)
        for trial in 1:300
            n = rand(rng, 1:11)
            weights = rand(rng, 1:20, n)
            profits = isodd(trial) ? 10 .* rand(rng, n) .- 2 : weights .+ rand(rng, n)
            capacity = rand(rng, 0:sum(weights))
            profit, items = solve_knapsack(profits, weights, capacity)
            @test profit ≈ _best_subset_profit(profits, weights, capacity) atol=1e-9
            @test sum(profits[items]; init=0.0) ≈ profit atol=1e-9
            @test sum(weights[items]; init=0) <= capacity
            @test allunique(items)
        end
    end
end

function test_knapsack_pricer_detection()
    function detect(build!)
        model = Model()
        variables = build!(model)
        return _knapsack_row(backend(model), index.(variables))
    end

    @testset "[knapsack_pricer] reads a 0-1 knapsack" begin
        weights, capacity = detect(model -> begin
            @variable(model, z[1:3], Bin)
            @constraint(model, 2z[1] + 5z[3] <= 7.5)
            z
        end)
        @test weights == [2, 0, 5]
        # Integer weights cannot use the half unit.
        @test capacity == 7
    end

    others = [
        ("fractional weight", m -> (@variable(m, z[1:2], Bin); @constraint(m, 1.5z[1] + z[2] <= 2); z)),
        ("negative weight", m -> (@variable(m, z[1:2], Bin); @constraint(m, z[1] - z[2] <= 0); z)),
        ("two rows", m -> (@variable(m, z[1:2], Bin); @constraint(m, [1:2], z[1] + z[2] <= 1); z)),
        ("equality row", m -> (@variable(m, z[1:2], Bin); @constraint(m, z[1] + z[2] == 1); z)),
        ("integer variable", m -> (@variable(m, 0 <= z[1:2] <= 3, Int); @constraint(m, z[1] + z[2] <= 4); z)),
        ("fixed variable", m -> (@variable(m, z[1:2], Bin); fix(z[1], 1); @constraint(m, z[1] + z[2] <= 1); z)),
        ("negative capacity", m -> (@variable(m, z[1:2], Bin); @constraint(m, z[1] + z[2] <= -1); z)),
        ("auxiliary variable", m -> (@variable(m, z[1:2], Bin); @variable(m, y, Bin); @constraint(m, z[1] + y <= 1); z)),
    ]
    for (name, build!) in others
        @testset "[knapsack_pricer] is not a 0-1 knapsack: $name" begin
            @test isnothing(detect(build!))
        end
    end
end

function test_knapsack_pricer_construction()
    @testset "[knapsack_pricer] receives the reduced costs" begin
        decomp = build_gap_decomp(random_gap_instance(1, 3; seed=42))
        pricer = KnapsackPricer(decomp, PricingSubproblemId(1))
        attribute = MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}()
        second = pricer.variables[2]
        terms = [MOI.ScalarAffineTerm(-4.0, second)]
        MOI.set(pricer, attribute, MOI.ScalarAffineFunction(terms, 0.0))
        @test pricer.costs == [0.0, -4.0, 0.0]
    end

    @testset "[knapsack_pricer] refuses another subproblem" begin
        decomp = build_gap_decomp(random_gap_instance(1, 3; seed=42))
        sp_id = PricingSubproblemId(1)
        MOI.add_variable(sp_model(decomp, sp_id))
        @test_throws ArgumentError KnapsackPricer(decomp, sp_id)
    end
end

function test_knapsack_pricer()
    test_knapsack_pricer_solve()
    test_knapsack_pricer_detection()
    test_knapsack_pricer_construction()
end
