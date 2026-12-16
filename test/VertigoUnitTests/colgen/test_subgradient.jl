# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

using Vertigo.ColGen: SubgradientPhase, insert_columns!, set_best_solution!,
    set_of_columns, _project_dual, _step_subgradient!

function test_subgradient_project_dual()
    # (row kind, sense, value, expected): the sign rules of a minimization,
    # reversed in maximization.
    cases = [
        ("= row", Vertigo.Reformulation.SAF_EQ, 1.0, -2.0, -2.0),
        (">= row, min, allowed", Vertigo.Reformulation.SAF_GEQ, 1.0, 2.0, 2.0),
        (">= row, min, wrong sign", Vertigo.Reformulation.SAF_GEQ, 1.0, -2.0, 0.0),
        ("<= row, min, wrong sign", Vertigo.Reformulation.SAF_LEQ, 1.0, 2.0, 0.0),
        (">= row, max, wrong sign", Vertigo.Reformulation.SAF_GEQ, -1.0, 2.0, 0.0),
        ("<= row, max, allowed", Vertigo.Reformulation.SAF_LEQ, -1.0, 2.0, 2.0),
    ]
    for (name, kind, sense, value, expected) in cases
        @testset "[subgradient] dual sign, $name" begin
            @test _project_dual(TaggedCI(1, kind), value, sense) ≈ expected atol=1e-10
        end
    end
end

function test_subgradient_step()
    @testset "[subgradient] one step from a hand-computed solution" begin
        # One machine, two tasks of cost 3 and 5, room for one task.
        inst = GAPInstance(1, 2, [3.0 5.0], [1.0 1.0], [1.0])
        ws = ColGenWorkspace(build_gap_decomp(inst), ColGenConfig())
        phase = SubgradientPhase(10)
        state = ws.subgradient
        Vertigo.ColGen.setup_reformulation!(ws, phase)
        task1, task2 = [row for (row, _) in coupling_constraints(ws.decomp)]

        # Each task starts at its cheapest cost.
        @test state.duals[task1] ≈ 3.0 atol=1e-10
        @test state.duals[task2] ≈ 5.0 atol=1e-10

        # At duals (4, 5) the machine takes task 1, at reduced cost 3 - 4 = -1:
        # the bound is 4 + 5 - 1 = 8 and only task 2 is not covered.
        state.duals[task1] = 4.0
        sp_id = PricingSubproblemId(1)
        z1 = only(z for z in subproblem_variables(ws.decomp, sp_id)
                  if original_cost(ws.decomp, sp_id, z) == 3.0)
        column = Vertigo.ColGen.PricingPrimalSolution(
            sp_id, Vertigo.Reformulation._SpSolution(sp_id, -1.0, [(z1, 1.0)])
        )
        duals = Vertigo.ColGen._subgradient_master_result(
            Vertigo.ColGen.get_master(ws), ws
        ).dual_sol
        columns = set_of_columns(ws)
        set_best_solution!(columns, sp_id, column)
        insert_columns!(ws, phase, columns)

        # Guessed gap 20%: target 8 * 1.2 = 9.6, step (9.6 - 8) / 1 = 1.6.
        _step_subgradient!(ws, phase, duals, 8.0)
        @test state.direction[task1] ≈ 0.0 atol=1e-10
        @test state.direction[task2] ≈ 1.0 atol=1e-10
        @test state.best_value ≈ 8.0 atol=1e-10
        @test state.duals[task1] ≈ 4.0 atol=1e-10
        @test state.duals[task2] ≈ 6.6 atol=1e-10
    end
end

function test_subgradient_unbounded_pure_master()
    @testset "[subgradient] rejects a pure master variable without upper bound" begin
        decomp = build_pure_master_y_decomp(y -> set_lower_bound(y, 0))
        ws = ColGenWorkspace(decomp, ColGenConfig(subgradient_iterations=10))
        @test_throws ["ArgumentError", "finite bounds on the pure master variables"] (
            run_column_generation(ws)
        )
    end
end

function test_subgradient()
    test_subgradient_project_dual()
    test_subgradient_step()
    test_subgradient_unbounded_pure_master()
end
