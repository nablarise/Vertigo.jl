using Vertigo.ColGen: is_subproblem_optional, optimize_pricing_problem!,
    PricingSubproblem, SubproblemMoiOptimizer, MasterDualSolution,
    DualMoiSolution, get_primal_bound, get_dual_bound

function test_colgen_pricing_optimization_optional_subproblem()
    for (name, conv_lb, expected) in [
        ("lower multiplicity 0 is optional", 0.0, true),
        ("lower multiplicity 1 is mandatory", 1.0, false),
        ("lower multiplicity 2 is mandatory", 2.0, false),
    ]
        @testset "[pricing_optimization] $name" begin
            sp_id = PricingSubproblemId(1)
            builder = DWReformulationBuilder{Int}(minimize=true)
            add_subproblem!(builder, sp_id, 0.0, conv_lb, 2.0)
            ws = ColGenWorkspace(build(builder), ColGenConfig())

            @test is_subproblem_optional(ws, sp_id) == expected
        end
    end
end

function test_colgen_pricing_optimization_dual_bound()
    @testset "[pricing_optimization] dual bound of a pricing stopped within its gap" begin
        # min -20 z. The mocked solver returns z = 1, of value -20, and stops
        # with -21 as the only bound it proved.
        sp = MOI.Utilities.MockOptimizer(MOI.Utilities.Model{Float64}())
        z = MOI.add_variable(sp)
        MOI.set(
            sp, MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(),
            MOI.ScalarAffineFunction([MOI.ScalarAffineTerm(-20.0, z)], 0.0)
        )
        MOI.Utilities.set_mock_optimize!(sp, mock -> begin
            MOI.Utilities.mock_optimize!(mock, [1.0])
            MOI.set(mock, MOI.ObjectiveBound(), -21.0)
        end)

        sp_id = PricingSubproblemId(1)
        builder = DWReformulationBuilder{Int}(minimize=true)
        add_subproblem!(builder, sp_id, 0.0, 1.0, 1.0)
        add_sp_variable!(builder, sp_id, z, -20.0)
        ws = ColGenWorkspace(build(builder), ColGenConfig())
        duals = MasterDualSolution(
            DualMoiSolution(0.0, Dict{TaggedCI,Float64}()), TaggedCI[]
        )

        result = optimize_pricing_problem!(
            ws, sp_id, PricingSubproblem(sp), SubproblemMoiOptimizer(), duals, false
        )

        @test get_primal_bound(result) ≈ -20.0 atol=1e-10
        @test get_dual_bound(result) ≈ -21.0 atol=1e-10
    end
end
