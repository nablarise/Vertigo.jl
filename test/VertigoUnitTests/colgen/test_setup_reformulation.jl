# Copyright (c) 2025 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

# Helper: read a variable's objective coefficient from the MOI model.
function _obj_coeff(model, var::MOI.VariableIndex)
    obj = MOI.get(
        model,
        MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}()
    )
    for term in obj.terms
        term.variable == var && return term.coefficient
    end
    return 0.0
end

"""
    build_phase_test_context()

Build a minimal ColGenWorkspace for testing phase transitions.

Master (MOI, minimization):
  min  5 λ₁ + 8 λ₂ + 3.5 y_cont + 7 y_int
  s.t. c1:  λ₁ + λ₂ + y_cont + y_int == 1   (EqualTo)
       c2:  λ₁ + λ₂                  <= 2   (LessThan, convexity UB)
       c3:                             >= 0   (GreaterThan, convexity LB)
       0 <= y_cont <= 10   (continuous)
       0 <= y_int  <= 5    (integer)

λ₁, λ₂ are column variables registered in the pool with
costs 5.0 and 8.0. y_cont, y_int are pure master variables.
No actual subproblem models are needed.
"""
function build_phase_test_context()
    model = MOI.Utilities.CachingOptimizer(
        MOI.Utilities.UniversalFallback(
            MOI.Utilities.Model{Float64}()
        ),
        HiGHS.Optimizer()
    )
    MOI.set(model, MOI.Silent(), true)
    MOI.set(model, MOI.ObjectiveSense(), MOI.MIN_SENSE)

    # Variables: λ₁, λ₂, y_cont, y_int
    λ1 = MOI.add_variable(model)
    λ2 = MOI.add_variable(model)
    y_cont = MOI.add_variable(model)
    y_int = MOI.add_variable(model)

    # Bounds
    for v in (λ1, λ2)
        MOI.add_constraint(model, v, MOI.GreaterThan(0.0))
    end
    MOI.add_constraint(model, y_cont, MOI.GreaterThan(0.0))
    MOI.add_constraint(model, y_cont, MOI.LessThan(10.0))
    MOI.add_constraint(model, y_int, MOI.GreaterThan(0.0))
    MOI.add_constraint(model, y_int, MOI.LessThan(5.0))
    MOI.add_constraint(model, y_int, MOI.Integer())

    # c1: λ₁ + λ₂ + y_cont + y_int == 1
    c1 = MOI.add_constraint(
        model,
        MOI.ScalarAffineFunction(
            [MOI.ScalarAffineTerm(1.0, λ1),
             MOI.ScalarAffineTerm(1.0, λ2),
             MOI.ScalarAffineTerm(1.0, y_cont),
             MOI.ScalarAffineTerm(1.0, y_int)],
            0.0
        ),
        MOI.EqualTo(1.0)
    )

    # c2: λ₁ + λ₂ <= 2 (convexity UB)
    c2 = MOI.add_constraint(
        model,
        MOI.ScalarAffineFunction(
            [MOI.ScalarAffineTerm(1.0, λ1),
             MOI.ScalarAffineTerm(1.0, λ2)],
            0.0
        ),
        MOI.LessThan(2.0)
    )

    # c3: 0 >= 0 (convexity LB)
    c3 = MOI.add_constraint(
        model,
        MOI.ScalarAffineFunction(
            MOI.ScalarAffineTerm{Float64}[], 0.0
        ),
        MOI.GreaterThan(0.0)
    )

    # Objective: 5 λ₁ + 8 λ₂ + 3.5 y_cont + 7 y_int
    MOI.set(model,
        MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(),
        MOI.ScalarAffineFunction(
            [MOI.ScalarAffineTerm(5.0, λ1),
             MOI.ScalarAffineTerm(8.0, λ2),
             MOI.ScalarAffineTerm(3.5, y_cont),
             MOI.ScalarAffineTerm(7.0, y_int)],
            0.0
        )
    )

    # Decomposition with pure master variables (no real subproblem).
    SpVar = MOI.VariableIndex
    CstrEq = typeof(c1)
    builder = DWReformulationBuilder{Nothing}(minimize=true)

    add_subproblem!(builder, PricingSubproblemId(1), 0.0, 0.0, 2.0)
    add_coupling_constraint!(builder, c1, 1.0)

    add_pure_master_variable!(
        builder, y_cont, 3.5, 0.0, 10.0, false
    )
    add_pure_master_coupling!(builder, y_cont, c1, 1.0)

    add_pure_master_variable!(
        builder, y_int, 7.0, 0.0, 5.0, true
    )
    add_pure_master_coupling!(builder, y_int, c1, 1.0)

    decomp = build(builder)

    # Column pool with two columns.
    pool = ColumnPool()
    sp_var_dummy = MOI.VariableIndex(9999)
    sp1 = PricingSubproblemId(1)
    sol1 = Vertigo.Reformulation._SpSolution(sp1, 5.0, [(sp_var_dummy, 1.0)])
    sol2 = Vertigo.Reformulation._SpSolution(sp1, 8.0, [(sp_var_dummy, 1.0)])
    record_column!(pool, λ1, sp1, sol1, 5.0)
    record_column!(pool, λ2, sp1, sol2, 8.0)

    conv_ub = Dict{PricingSubproblemId,TaggedCI}(sp1 => TaggedCI(c2))
    conv_lb = Dict{PricingSubproblemId,TaggedCI}(sp1 => TaggedCI(c3))

    set_models!(decomp, model, Dict{PricingSubproblemId,Any}(), conv_ub, conv_lb)

    config = ColGenConfig()
    ws = ColGenWorkspace(decomp, pool,
        Dict{TaggedCI,Tuple{MOI.VariableIndex,MOI.VariableIndex}}(),
        Dict{TaggedCI,MOI.VariableIndex}(),
        Dict{TaggedCI,MOI.VariableIndex}(),
        config
    )

    return ws, (λ1=λ1, λ2=λ2, y_cont=y_cont, y_int=y_int)
end

# ──────────────────────────────────────────────────────────────────

function test_setup_reformulation_phase0_relaxes_integrality()
    @testset "[setup_reformulation] phase 0 relaxes integrality" begin
        ws, _ = build_phase_test_context()
        model = master_model(ws.decomp)

        int_cis = MOI.get(model,
            MOI.ListOfConstraintIndices{
                MOI.VariableIndex,MOI.Integer
            }())
        @test length(int_cis) == 1

        Vertigo.ColGen.setup_reformulation!(ws, Phase0())

        int_cis2 = MOI.get(model,
            MOI.ListOfConstraintIndices{
                MOI.VariableIndex,MOI.Integer
            }())
        @test isempty(int_cis2)

        # Artificial variables were created for c1 (EqualTo)
        # and convexity constraints.
        @test !isempty(ws.eq_art_vars)
    end
end

function test_setup_reformulation_phase0_relaxes_branching_constraint()
    @testset "[setup_reformulation] phase 0 relaxes a branching constraint" begin
        ws, _ = build_phase_test_context()
        model = master_model(ws.decomp)

        # Branching up on a variable no column of the pool covers: 0 >= 1.
        br = MOI.add_constraint(
            model,
            MOI.ScalarAffineFunction(MOI.ScalarAffineTerm{Float64}[], 0.0),
            MOI.GreaterThan(1.0)
        )
        push!(ws.branching_constraints,
            Vertigo.ColGen.ActiveBranchingConstraint(TaggedCI(br), (1, 1))
        )

        Vertigo.ColGen.setup_reformulation!(ws, Phase0())

        @test haskey(ws.geq_art_vars, TaggedCI(br))
        MOI.optimize!(model)
        @test MOI.get(model, MOI.TerminationStatus()) == MOI.OPTIMAL
    end
end

function test_setup_reformulation_phase0_simplex_strategy()
    attr = MOI.RawOptimizerAttribute("simplex_strategy")

    # HiGHS strategies: 0 lets it choose, 1 (its default) is dual, 4 is primal.
    @testset "[setup_reformulation] phase 0 lets HiGHS choose the simplex" begin
        ws, _ = build_phase_test_context()
        model = master_model(ws.decomp)

        Vertigo.ColGen.setup_reformulation!(ws, Phase0())

        @test MOI.get(model, attr) == 0
    end

    @testset "[setup_reformulation] phase 0 keeps the user's simplex strategy" begin
        ws, _ = build_phase_test_context()
        model = master_model(ws.decomp)
        MOI.set(model, attr, 1)

        Vertigo.ColGen.setup_reformulation!(ws, Phase0())

        @test MOI.get(model, attr) == 1
    end
end

function test_setup_reformulation_phase1_zeroes_costs()
    @testset "[setup_reformulation] phase 1 zeroes all variable costs" begin
        ws, vars = build_phase_test_context()
        model = master_model(ws.decomp)

        Vertigo.ColGen.setup_reformulation!(ws, Phase0())

        # Original costs still present after phase 0.
        @test _obj_coeff(model, vars.λ1) ≈ 5.0
        @test _obj_coeff(model, vars.λ2) ≈ 8.0
        @test _obj_coeff(model, vars.y_cont) ≈ 3.5
        @test _obj_coeff(model, vars.y_int) ≈ 7.0

        Vertigo.ColGen.setup_reformulation!(ws, Phase1())

        # All original costs zeroed.
        @test _obj_coeff(model, vars.λ1) ≈ 0.0
        @test _obj_coeff(model, vars.λ2) ≈ 0.0
        @test _obj_coeff(model, vars.y_cont) ≈ 0.0
        @test _obj_coeff(model, vars.y_int) ≈ 0.0
    end
end

function test_teardown_reformulation_phase1_restores_costs()
    @testset "[teardown_reformulation] phase 1 restores the original costs" begin
        ws, vars = build_phase_test_context()
        model = master_model(ws.decomp)

        Vertigo.ColGen.setup_reformulation!(ws, Phase0())
        Vertigo.ColGen.setup_reformulation!(ws, Phase1())
        Vertigo.ColGen.teardown_reformulation!(ws, Phase1())

        # Column costs from the pool (build_phase_test_context).
        @test _obj_coeff(model, vars.λ1) ≈ 5.0 atol=1e-10
        @test _obj_coeff(model, vars.λ2) ≈ 8.0 atol=1e-10
        # Pure master variable costs from the decomposition.
        @test _obj_coeff(model, vars.y_cont) ≈ 3.5 atol=1e-10
        @test _obj_coeff(model, vars.y_int) ≈ 7.0 atol=1e-10
    end
end

function test_teardown_reformulation_phase1_restores_new_column_cost()
    @testset "[teardown_reformulation] phase 1 restores a column it inserted" begin
        ws, _ = build_phase_test_context()
        model = master_model(ws.decomp)

        Vertigo.ColGen.setup_reformulation!(ws, Phase0())
        Vertigo.ColGen.setup_reformulation!(ws, Phase1())

        # A column inserted during Phase 1 enters the master at cost 0.
        λ3 = MOI.add_variable(model)
        MOI.add_constraint(model, λ3, MOI.GreaterThan(0.0))
        sp1 = PricingSubproblemId(1)
        sol3 = Vertigo.Reformulation._SpSolution(
            sp1, 6.0, [(MOI.VariableIndex(9999), 1.0)]
        )
        record_column!(ws.pool, λ3, sp1, sol3, 6.0)
        @test _obj_coeff(model, λ3) ≈ 0.0 atol=1e-10

        Vertigo.ColGen.teardown_reformulation!(ws, Phase1())

        @test _obj_coeff(model, λ3) ≈ 6.0 atol=1e-10
    end
end

function test_setup_reformulation_phase2_removes_art_vars()
    @testset "[setup_reformulation] phase 2 removes artificial variables" begin
        ws, _ = build_phase_test_context()

        Vertigo.ColGen.setup_reformulation!(ws, Phase0())

        n_art = length(ws.eq_art_vars) +
                length(ws.leq_art_vars) +
                length(ws.geq_art_vars)
        @test n_art > 0

        Vertigo.ColGen.setup_reformulation!(ws, Phase1())
        Vertigo.ColGen.teardown_reformulation!(ws, Phase1())
        Vertigo.ColGen.setup_reformulation!(ws, Phase2())

        @test isempty(ws.eq_art_vars)
        @test isempty(ws.leq_art_vars)
        @test isempty(ws.geq_art_vars)
    end
end

function test_setup_reformulation_full_sequence()
    @testset "[setup_reformulation] full phase 0 → 1 → 2 roundtrip" begin
        ws, vars = build_phase_test_context()
        model = master_model(ws.decomp)

        @test _obj_coeff(model, vars.λ1) ≈ 5.0
        @test _obj_coeff(model, vars.λ2) ≈ 8.0
        @test _obj_coeff(model, vars.y_cont) ≈ 3.5
        @test _obj_coeff(model, vars.y_int) ≈ 7.0

        Vertigo.ColGen.setup_reformulation!(ws, Phase0())

        @test _obj_coeff(model, vars.λ1) ≈ 5.0
        @test _obj_coeff(model, vars.λ2) ≈ 8.0
        @test _obj_coeff(model, vars.y_cont) ≈ 3.5
        @test _obj_coeff(model, vars.y_int) ≈ 7.0

        Vertigo.ColGen.setup_reformulation!(ws, Phase1())

        @test _obj_coeff(model, vars.λ1) ≈ 0.0
        @test _obj_coeff(model, vars.λ2) ≈ 0.0
        @test _obj_coeff(model, vars.y_cont) ≈ 0.0
        @test _obj_coeff(model, vars.y_int) ≈ 0.0

        Vertigo.ColGen.teardown_reformulation!(ws, Phase1())
        Vertigo.ColGen.setup_reformulation!(ws, Phase2())

        # Model should still solve.
        MOI.optimize!(model)
        status = MOI.get(model, MOI.TerminationStatus())
        @test status == MOI.OPTIMAL

        # All costs intact after full roundtrip.
        @test _obj_coeff(model, vars.λ1) ≈ 5.0
        @test _obj_coeff(model, vars.λ2) ≈ 8.0
        @test _obj_coeff(model, vars.y_cont) ≈ 3.5
        @test _obj_coeff(model, vars.y_int) ≈ 7.0
    end
end

# ──────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────

function test_setup_reformulation()
    test_setup_reformulation_phase0_relaxes_integrality()
    test_setup_reformulation_phase0_relaxes_branching_constraint()
    test_setup_reformulation_phase0_simplex_strategy()
    test_setup_reformulation_phase1_zeroes_costs()
    test_teardown_reformulation_phase1_restores_costs()
    test_teardown_reformulation_phase1_restores_new_column_cost()
    test_setup_reformulation_phase2_removes_art_vars()
    test_setup_reformulation_full_sequence()
end
