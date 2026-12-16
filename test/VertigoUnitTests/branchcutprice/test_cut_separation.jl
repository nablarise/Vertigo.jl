# Copyright (c) 2025 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

using Vertigo.BranchCutPrice: _separate_and_add_cuts!

function test_cut_separation_after_column_insertion()
    @testset "[cut_separation] separates after a column is added to the master" begin
        # Column generation can stop on the iteration that adds columns, so
        # the last master solution does not cover them.
        inst = random_gap_instance(2, 5; seed=42)
        separated = Any[]
        separator = CustomCutSeparator(function (x)
            push!(separated, x)
            return SeparatedCut{Tuple{Int,Int}}[]
        end)
        space = BranchCutPriceWorkspace(
            build_gap_decomp(inst), BranchCutPriceConfig(separator=separator)
        )
        cg_output = run_column_generation(space.ws)
        @test cg_output.status == Vertigo.ColGen.optimal
        column = MOI.add_variable(space.backend)
        MOI.add_constraint(space.backend, column, MOI.GreaterThan(0.0))

        @test _separate_and_add_cuts!(space, cg_output) == 0

        # The point to separate assigns every task exactly once.
        x = only(separated)
        for t in 1:inst.n_tasks
            @test sum(get(x, (k, t), 0.0) for k in 1:inst.n_machines) ≈ 1.0 atol=1e-6
        end
    end
end

function test_cut_separation()
    test_cut_separation_after_column_insertion()
end
