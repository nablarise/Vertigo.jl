# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

# Capacitated lot sizing with setup times: 3 items, 6 periods. Production `x`
# and stock `s` are continuous, setups `y` are binary (#159).
function _lot_sizing_decomposition()
    demand = [0 40 30 0 50 20; 20 0 40 30 0 40; 30 20 0 40 30 0]
    setup_time = [10, 15, 10]
    setup_cost = [100, 150, 80]
    holding_cost = [1, 2, 1]
    capacity = 90
    items, periods = axes(demand)
    max_production(i, t) = min(sum(demand[i, t:end]), capacity - setup_time[i])

    model = Model(HiGHS.Optimizer)
    @variable(model, x[i in items, t in periods] >= 0)
    @variable(model, s[i in items, t in periods] >= 0)
    @variable(model, y[i in items, t in periods], Bin)
    @constraint(model, balance[i in items, t in periods],
        (t == 1 ? 0.0 : s[i, t-1]) + x[i, t] - s[i, t] == demand[i, t])
    @constraint(model, setup_row[i in items, t in periods],
        x[i, t] <= max_production(i, t) * y[i, t])
    @constraint(model, capacity_row[t in periods],
        sum(x[i, t] + setup_time[i] * y[i, t] for i in items) <= capacity)
    @objective(model, Min,
        sum(setup_cost[i] * y[i, t] + holding_cost[i] * s[i, t]
            for i in items, t in periods))

    decomp, _ = @dantzig_wolfe model begin
        x[i, _] => subproblem(i)
        s[i, _] => subproblem(i)
        y[i, _] => subproblem(i)
        balance[i, _] => subproblem(i)
        setup_row[i, _] => subproblem(i)
        capacity_row[_] => master()
    end
    return decomp
end

function test_lot_sizing_e2e()
    strategies = (
        "most fractional" => Vertigo.MostFractionalBranching(),
        "strong branching" => MultiPhaseStrongBranching(),
    )
    for (name, branching_strategy) in strategies
        @testset "[lot_sizing] continuous subproblem variables, $name" begin
            ws = BranchCutPriceWorkspace(
                _lot_sizing_decomposition(),
                BranchCutPriceConfig(
                    node_limit = 200, rmp_heuristic = false,
                    branching_strategy = branching_strategy
                )
            )
            output = run_branch_and_price(ws)
            @test output.status == Vertigo.OPTIMAL
            # Optimum of the compact MIP solved by HiGHS.
            @test output.incumbent.obj_value ≈ 1375.0 atol=1e-4
            @test output.best_dual_bound ≈ 1375.0 atol=1e-4
        end
    end
end
