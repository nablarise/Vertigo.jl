# Copyright (c) 2025 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

# ────────────────────────────────────────────────────────────────────────────────────────
# HELPERS
# ────────────────────────────────────────────────────────────────────────────────────────

function _make_primal_sol(var_values::Dict{MOI.VariableIndex,Float64})
    obj = sum(values(var_values); init=0.0)
    return MasterPrimalSolution(PrimalMoiSolution(obj, var_values))
end

# Add a single column to a context's pool using a fresh MOI.VariableIndex as master var.
function _add_test_column!(ws, master_var_id::Int, sp_id_val::Int, cost::Float64)
    sp_id = PricingSubproblemId(sp_id_val)
    sp_var = MOI.VariableIndex(master_var_id + 1000)   # unique SP var
    sol = Vertigo.Reformulation._SpSolution(sp_id, cost, [(sp_var, 1.0)])
    master_var = MOI.VariableIndex(master_var_id)
    record_column!(ws.pool, master_var, sp_id, sol, cost)
    return master_var
end

# ────────────────────────────────────────────────────────────────────────────────────────
# _project_if_integral
# ────────────────────────────────────────────────────────────────────────────────────────

function test_ip_project_integral_solution()
    @testset "[ip_management] _project_if_integral integral columns" begin
        inst = random_gap_instance(1, 1; seed=1)
        ws = build_gap_context(inst)

        mv1 = _add_test_column!(ws, 500, 1, 7.0)
        mv2 = _add_test_column!(ws, 501, 1, 3.0)

        var_values = Dict{MOI.VariableIndex,Float64}(mv1 => 1.0, mv2 => 0.0)
        sol = _make_primal_sol(var_values)

        result, cut = Vertigo.ColGen._project_if_integral(sol, ws)

        @test !isnothing(result)
        @test cut == false
        @test result.obj_value ≈ 7.0
        @test length(result.non_zero_integral) == 1
        @test result.non_zero_integral[1] == (mv1, 1)
    end
end

function test_ip_project_fractional_solution()
    @testset "[ip_management] _project_if_integral fractional returns nothing" begin
        inst = random_gap_instance(1, 1; seed=2)
        ws = build_gap_context(inst)

        mv = _add_test_column!(ws, 502, 1, 5.0)
        var_values = Dict{MOI.VariableIndex,Float64}(mv => 0.5)
        sol = _make_primal_sol(var_values)

        result, cut = Vertigo.ColGen._project_if_integral(sol, ws)
        @test isnothing(result)
        @test cut == false
    end
end

function test_ip_project_empty_pool()
    @testset "[ip_management] _project_if_integral empty pool is integral (obj=0)" begin
        inst = random_gap_instance(1, 1; seed=3)
        ws = build_gap_context(inst)

        sol = _make_primal_sol(Dict{MOI.VariableIndex,Float64}())
        result, cut = Vertigo.ColGen._project_if_integral(sol, ws)

        @test !isnothing(result)
        @test result.obj_value ≈ 0.0
        @test isempty(result.non_zero_integral)
        @test cut == false
    end
end

function test_ip_project_missing_var_defaults_zero()
    @testset "[ip_management] _project_if_integral missing var defaults to 0.0 (integral)" begin
        inst = random_gap_instance(1, 1; seed=4)
        ws = build_gap_context(inst)

        _add_test_column!(ws, 503, 1, 9.0)
        # Primal sol does not mention the column var → defaults to 0.0 (integral, ival=0)
        sol = _make_primal_sol(Dict{MOI.VariableIndex,Float64}())
        result, cut = Vertigo.ColGen._project_if_integral(sol, ws)

        @test !isnothing(result)
        @test cut == false
        @test result.obj_value ≈ 0.0
        @test isempty(result.non_zero_integral)
    end
end

function test_ip_project_near_integer_within_tol()
    @testset "[ip_management] _project_if_integral near-integer within tolerance" begin
        inst = random_gap_instance(1, 1; seed=5)
        ws = build_gap_context(inst)

        mv = _add_test_column!(ws, 504, 1, 4.0)
        # 1.0 - 1e-6 is within tol=1e-5 of 1.0 → integral
        var_values = Dict{MOI.VariableIndex,Float64}(mv => 1.0 - 1e-6)
        sol = _make_primal_sol(var_values)
        result, cut = Vertigo.ColGen._project_if_integral(sol, ws)

        @test !isnothing(result)
        @test cut == false
        @test result.obj_value ≈ 4.0
    end
end

function test_ip_project_multiplicity_greater_than_one()
    @testset "[ip_management] _project_if_integral multiplicity > 1 (identical SPs)" begin
        inst = random_gap_instance(1, 1; seed=6)
        ws = build_gap_context(inst)

        mv = _add_test_column!(ws, 505, 1, 2.0)
        # val=3.0 → rounded=3, ival=3
        var_values = Dict{MOI.VariableIndex,Float64}(mv => 3.0)
        sol = _make_primal_sol(var_values)
        result, cut = Vertigo.ColGen._project_if_integral(sol, ws)

        @test !isnothing(result)
        @test cut == false
        @test result.obj_value ≈ 6.0
        @test result.non_zero_integral[1] == (mv, 3)
    end
end

# ────────────────────────────────────────────────────────────────────────────────────────
# _project_if_integral with pure master variables
# ────────────────────────────────────────────────────────────────────────────────────────

function _add_test_pure_master_var!(ws, var_id::Int, cost::Float64, is_integer::Bool)
    pmv = Vertigo.ColGen.PureMasterVariableData(
        MOI.VariableIndex(var_id), cost, 0.0, 1.0, is_integer,
        Vertigo.Reformulation.CouplingEntry[]
    )
    push!(ws.decomp.pure_master_vars, pmv)
    return MOI.VariableIndex(var_id)
end

function test_ip_project_integral_with_integer_pure_master()
    @testset "[ip_management] _project_if_integral integer pure master integral" begin
        inst = random_gap_instance(1, 1; seed=30)
        ws = build_gap_context(inst)

        mv = _add_test_column!(ws, 700, 1, 5.0)
        pmv_id = _add_test_pure_master_var!(ws, 701, 3.0, true)

        var_values = Dict{MOI.VariableIndex,Float64}(
            mv => 1.0, pmv_id => 2.0
        )
        sol = _make_primal_sol(var_values)
        result, cut = Vertigo.ColGen._project_if_integral(sol, ws)

        @test !isnothing(result)
        @test cut == false
        # 5.0 + 3.0 * 2 = 11.0
        @test result.obj_value ≈ 11.0
        @test length(result.non_zero_integral) == 2
    end
end

function test_ip_project_fractional_integer_pure_master()
    @testset "[ip_management] _project_if_integral fractional integer pure master → nothing" begin
        inst = random_gap_instance(1, 1; seed=31)
        ws = build_gap_context(inst)

        mv = _add_test_column!(ws, 710, 1, 5.0)
        pmv_id = _add_test_pure_master_var!(ws, 711, 3.0, true)

        var_values = Dict{MOI.VariableIndex,Float64}(
            mv => 1.0, pmv_id => 0.5
        )
        sol = _make_primal_sol(var_values)
        result, cut = Vertigo.ColGen._project_if_integral(sol, ws)

        @test isnothing(result)
        @test cut == false
    end
end

function test_ip_project_with_continuous_pure_master()
    @testset "[ip_management] _project_if_integral continuous pure master always passes" begin
        inst = random_gap_instance(1, 1; seed=32)
        ws = build_gap_context(inst)

        mv = _add_test_column!(ws, 720, 1, 5.0)
        pmv_id = _add_test_pure_master_var!(ws, 721, 4.0, false)

        var_values = Dict{MOI.VariableIndex,Float64}(
            mv => 1.0, pmv_id => 0.75
        )
        sol = _make_primal_sol(var_values)
        result, cut = Vertigo.ColGen._project_if_integral(sol, ws)

        @test !isnothing(result)
        @test cut == false
        # 5.0 + 4.0 * 0.75 = 8.0
        @test result.obj_value ≈ 8.0
        @test length(result.non_zero_continuous) == 1
        @test result.non_zero_continuous[1][1] == pmv_id
        @test result.non_zero_continuous[1][2] ≈ 0.75
    end
end

function test_ip_project_mixed_columns_and_pure_master()
    @testset "[ip_management] _project_if_integral mixed columns + pure master" begin
        inst = random_gap_instance(1, 1; seed=33)
        ws = build_gap_context(inst)

        mv1 = _add_test_column!(ws, 730, 1, 2.0)
        mv2 = _add_test_column!(ws, 731, 1, 3.0)
        pmv_int = _add_test_pure_master_var!(ws, 732, 7.0, true)
        pmv_cont = _add_test_pure_master_var!(ws, 733, 1.5, false)

        var_values = Dict{MOI.VariableIndex,Float64}(
            mv1 => 1.0, mv2 => 2.0,
            pmv_int => 1.0, pmv_cont => 0.4
        )
        sol = _make_primal_sol(var_values)
        result, cut = Vertigo.ColGen._project_if_integral(sol, ws)

        @test !isnothing(result)
        @test cut == false
        # 2.0*1 + 3.0*2 + 7.0*1 + 1.5*0.4 = 15.6
        @test result.obj_value ≈ 15.6
        @test length(result.non_zero_integral) == 3
        @test length(result.non_zero_continuous) == 1
    end
end

function test_ip_project_objective_constant()
    @testset "[ip_management] _project_if_integral counts the objective constant" begin
        # One machine, one task; the master objective is 0 + 100.
        inst = GAPInstance(1, 1, fill(1.0, 1, 1), fill(1.0, 1, 1), [1.0])
        ws = build_gap_context(inst)
        MOI.modify(
            master_model(ws.decomp),
            MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(),
            MOI.ScalarConstantChange(100.0)
        )
        mv = _add_test_column!(ws, 740, 1, 7.0)
        pmv = _add_test_pure_master_var!(ws, 741, 2.0, true)

        sol = _make_primal_sol(Dict{MOI.VariableIndex,Float64}(mv => 1.0, pmv => 1.0))
        result, _ = Vertigo.ColGen._project_if_integral(sol, ws)

        @test !isnothing(result)
        # 100 + 7.0*1 + 2.0*1
        @test result.obj_value ≈ 109.0 atol=1e-10
    end
end

# ────────────────────────────────────────────────────────────────────────────────────────
# _project_if_integral with fractional columns (#159)
# ────────────────────────────────────────────────────────────────────────────────────────

# One subproblem with an integer variable z1 and a continuous variable z2, and
# one column per entry of `plans`, a tuple (z1, z2, cost).
function _mixed_integer_columns_context(plans)
    sp_id = PricingSubproblemId(1)
    z1, z2 = MOI.VariableIndex.((1, 2))
    builder = DWReformulationBuilder{Int}(minimize=true)
    add_subproblem!(builder, sp_id, 0.0, 0.0, 2.0)
    add_sp_variable!(builder, sp_id, z1, 1.0, true)
    add_sp_variable!(builder, sp_id, z2, 1.0, false)
    decomp = build(builder)
    master = MOI.Utilities.Model{Float64}()
    MOI.set(
        master, MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(),
        MOI.ScalarAffineFunction(MOI.ScalarAffineTerm{Float64}[], 0.0)
    )
    set_models!(
        decomp, master, Dict{PricingSubproblemId,Any}(),
        Dict{PricingSubproblemId,TaggedCI}(), Dict{PricingSubproblemId,TaggedCI}()
    )
    ws = ColGenWorkspace(decomp, ColumnPool(),
        Dict{TaggedCI,Tuple{MOI.VariableIndex,MOI.VariableIndex}}(),
        Dict{TaggedCI,MOI.VariableIndex}(),
        Dict{TaggedCI,MOI.VariableIndex}(),
        ColGenConfig()
    )
    col_vars = MOI.VariableIndex.(800 .+ eachindex(plans))
    for (col_var, (v1, v2, cost)) in zip(col_vars, plans)
        sol = Vertigo.Reformulation._SpSolution(sp_id, cost, [(z1, v1), (z2, v2)])
        record_column!(ws.pool, col_var, sp_id, sol, cost)
    end
    return ws, col_vars
end

function test_ip_project_fractional_columns()
    @testset "[ip_management] _project_if_integral columns that average to a solution" begin
        ws, (a, b) = _mixed_integer_columns_context([(1.0, 2.0, 10.0), (1.0, 6.0, 20.0)])
        sol = _make_primal_sol(Dict(a => 0.25, b => 0.75))
        result, _ = Vertigo.ColGen._project_if_integral(sol, ws)
        @test !isnothing(result)
        # 0.25 * 10 + 0.75 * 20
        @test result.obj_value ≈ 17.5 atol=1e-10
        @test isempty(result.non_zero_integral)
        @test Set(result.non_zero_continuous) == Set([(a, 0.25), (b, 0.75)])
        @test !Vertigo.ColGen.is_master_integral(sol, ws)
    end

    @testset "[ip_management] _project_if_integral rejects $name" for (name, plans, λ) in (
        # z1 = 0.5 * 1
        ("a fractional integer variable", [(1.0, 2.0, 1.0), (0.0, 6.0, 1.0)], (0.5, 0.5)),
        # z1 = 0.5 * 2 = 1, with half a copy
        ("a fractional number of copies", [(2.0, 2.0, 1.0)], (0.5,)),
        # z1 = 0.5 * 1 + 0.5 * 1 + 1 * 1 = 2, split between two copies
        ("two copies", [(1.0, 2.0, 1.0), (1.0, 6.0, 1.0), (1.0, 4.0, 1.0)], (0.5, 0.5, 1.0)),
    )
        ws, col_vars = _mixed_integer_columns_context(plans)
        sol = _make_primal_sol(Dict(zip(col_vars, λ)))
        result, _ = Vertigo.ColGen._project_if_integral(sol, ws)
        @test isnothing(result)
    end

    @testset "[ip_management] _project_if_integral rejects averaged columns with a fractional pure master" begin
        ws, (a, b) = _mixed_integer_columns_context([(1.0, 2.0, 10.0), (1.0, 6.0, 20.0)])
        y = _add_test_pure_master_var!(ws, 810, 1.0, true)
        sol = _make_primal_sol(Dict(a => 0.25, b => 0.75, y => 0.5))
        result, _ = Vertigo.ColGen._project_if_integral(sol, ws)
        @test isnothing(result)
    end
end

# ────────────────────────────────────────────────────────────────────────────────────────
# is_master_integral
# ────────────────────────────────────────────────────────────────────────────────────────

# One machine, one task; values set by hand, no solver.
function _one_task_context()
    return build_gap_context(
        GAPInstance(1, 1, fill(1.0, 1, 1), fill(1.0, 1, 1), [1.0])
    )
end

function test_ip_is_master_integral()
    @testset "[ip_management] is_master_integral integral columns and pure master" begin
        ws = _one_task_context()
        mv = _add_test_column!(ws, 750, 1, 5.0)
        y = _add_test_pure_master_var!(ws, 751, 3.0, true)
        sol = _make_primal_sol(Dict{MOI.VariableIndex,Float64}(mv => 1.0, y => 2.0))
        @test Vertigo.ColGen.is_master_integral(sol, ws)
    end

    @testset "[ip_management] is_master_integral fractional column" begin
        ws = _one_task_context()
        mv1 = _add_test_column!(ws, 752, 1, 5.0)
        mv2 = _add_test_column!(ws, 753, 1, 4.0)
        sol = _make_primal_sol(Dict{MOI.VariableIndex,Float64}(mv1 => 0.5, mv2 => 0.5))
        @test !Vertigo.ColGen.is_master_integral(sol, ws)
    end

    @testset "[ip_management] is_master_integral fractional integer pure master" begin
        ws = _one_task_context()
        mv = _add_test_column!(ws, 754, 1, 5.0)
        y = _add_test_pure_master_var!(ws, 755, 3.0, true)
        sol = _make_primal_sol(Dict{MOI.VariableIndex,Float64}(mv => 1.0, y => 0.5))
        @test !Vertigo.ColGen.is_master_integral(sol, ws)
    end

    @testset "[ip_management] is_master_integral fractional continuous pure master" begin
        ws = _one_task_context()
        mv = _add_test_column!(ws, 756, 1, 5.0)
        y = _add_test_pure_master_var!(ws, 757, 3.0, false)
        sol = _make_primal_sol(Dict{MOI.VariableIndex,Float64}(mv => 1.0, y => 0.5))
        @test Vertigo.ColGen.is_master_integral(sol, ws)
    end

    @testset "[ip_management] is_master_integral nonzero artificial variable" begin
        ws = _one_task_context()
        mv = _add_test_column!(ws, 758, 1, 5.0)
        s_pos = MOI.VariableIndex(759)
        s_neg = MOI.VariableIndex(760)
        fake_ci = TaggedCI(MOI.ConstraintIndex{MOI.ScalarAffineFunction{Float64},MOI.EqualTo{Float64}}(87))
        ws.eq_art_vars[fake_ci] = (s_pos, s_neg)
        sol = _make_primal_sol(Dict{MOI.VariableIndex,Float64}(mv => 1.0, s_pos => 1.0))
        @test !Vertigo.ColGen.is_master_integral(sol, ws)
    end
end

# ────────────────────────────────────────────────────────────────────────────────────────
# _has_artificial_vars_in_solution
# ────────────────────────────────────────────────────────────────────────────────────────

function test_ip_has_art_eq_active()
    @testset "[ip_management] _has_artificial_vars eq art var active" begin
        inst = random_gap_instance(1, 1; seed=7)
        ws = build_gap_context(inst)

        fake_ci = TaggedCI(MOI.ConstraintIndex{MOI.ScalarAffineFunction{Float64},MOI.EqualTo{Float64}}(99))
        s_pos = MOI.VariableIndex(200)
        s_neg = MOI.VariableIndex(201)
        ws.eq_art_vars[fake_ci] = (s_pos, s_neg)

        # s_pos active
        var_values = Dict{MOI.VariableIndex,Float64}(s_pos => 0.5, s_neg => 0.0)
        sol = _make_primal_sol(var_values)
        @test Vertigo.ColGen._has_artificial_vars_in_solution(ws, sol) == true

        # both zero
        var_values2 = Dict{MOI.VariableIndex,Float64}(s_pos => 0.0, s_neg => 0.0)
        sol2 = _make_primal_sol(var_values2)
        @test Vertigo.ColGen._has_artificial_vars_in_solution(ws, sol2) == false
    end
end

function test_ip_has_art_leq_active()
    @testset "[ip_management] _has_artificial_vars leq art var active" begin
        inst = random_gap_instance(1, 1; seed=8)
        ws = build_gap_context(inst)

        fake_ci = TaggedCI(MOI.ConstraintIndex{MOI.ScalarAffineFunction{Float64},MOI.LessThan{Float64}}(98))
        s = MOI.VariableIndex(202)
        ws.leq_art_vars[fake_ci] = s

        var_values = Dict{MOI.VariableIndex,Float64}(s => 1e-4)
        sol = _make_primal_sol(var_values)
        @test Vertigo.ColGen._has_artificial_vars_in_solution(ws, sol) == true

        # within tolerance
        var_values2 = Dict{MOI.VariableIndex,Float64}(s => 1e-6)
        sol2 = _make_primal_sol(var_values2)
        @test Vertigo.ColGen._has_artificial_vars_in_solution(ws, sol2) == false
    end
end

function test_ip_has_art_geq_active()
    @testset "[ip_management] _has_artificial_vars geq art var active" begin
        inst = random_gap_instance(1, 1; seed=9)
        ws = build_gap_context(inst)

        fake_ci = TaggedCI(MOI.ConstraintIndex{MOI.ScalarAffineFunction{Float64},MOI.GreaterThan{Float64}}(97))
        s = MOI.VariableIndex(203)
        ws.geq_art_vars[fake_ci] = s

        var_values = Dict{MOI.VariableIndex,Float64}(s => 2e-5)
        sol = _make_primal_sol(var_values)
        @test Vertigo.ColGen._has_artificial_vars_in_solution(ws, sol) == true

        var_values2 = Dict{MOI.VariableIndex,Float64}(s => 0.0)
        sol2 = _make_primal_sol(var_values2)
        @test Vertigo.ColGen._has_artificial_vars_in_solution(ws, sol2) == false
    end
end

function test_ip_has_art_no_art_vars()
    @testset "[ip_management] _has_artificial_vars no art vars always false" begin
        inst = random_gap_instance(1, 1; seed=10)
        ws = build_gap_context(inst)  # art var dicts are empty

        var_values = Dict{MOI.VariableIndex,Float64}(MOI.VariableIndex(5) => 100.0)
        sol = _make_primal_sol(var_values)
        @test Vertigo.ColGen._has_artificial_vars_in_solution(ws, sol) == false
    end
end

# ────────────────────────────────────────────────────────────────────────────────────────
# check_primal_ip_feasibility!
# ────────────────────────────────────────────────────────────────────────────────────────

function test_ip_check_with_art_vars_active()
    @testset "[ip_management] check_primal_ip_feasibility! art vars → nothing" begin
        inst = random_gap_instance(1, 1; seed=11)
        ws = build_gap_context(inst)

        s_pos = MOI.VariableIndex(300)
        s_neg = MOI.VariableIndex(301)
        fake_ci = TaggedCI(MOI.ConstraintIndex{MOI.ScalarAffineFunction{Float64},MOI.EqualTo{Float64}}(88))
        ws.eq_art_vars[fake_ci] = (s_pos, s_neg)

        var_values = Dict{MOI.VariableIndex,Float64}(s_pos => 1.0)
        sol = _make_primal_sol(var_values)

        result, cut = check_primal_ip_feasibility!(sol, ws, Phase2())
        @test isnothing(result)
        @test cut == false
    end
end

function test_ip_check_no_art_vars_integral()
    @testset "[ip_management] check_primal_ip_feasibility! no art vars + integral → sol" begin
        inst = random_gap_instance(1, 1; seed=12)
        ws = build_gap_context(inst)

        mv = _add_test_column!(ws, 600, 1, 10.0)
        var_values = Dict{MOI.VariableIndex,Float64}(mv => 1.0)
        sol = _make_primal_sol(var_values)

        result, cut = check_primal_ip_feasibility!(sol, ws, Phase2())
        @test !isnothing(result)
        @test result.obj_value ≈ 10.0
        @test cut == false
    end
end

function test_ip_check_no_art_vars_fractional()
    @testset "[ip_management] check_primal_ip_feasibility! no art vars + fractional → nothing" begin
        inst = random_gap_instance(1, 1; seed=13)
        ws = build_gap_context(inst)

        mv = _add_test_column!(ws, 601, 1, 10.0)
        var_values = Dict{MOI.VariableIndex,Float64}(mv => 0.3)
        sol = _make_primal_sol(var_values)

        result, cut = check_primal_ip_feasibility!(sol, ws, Phase2())
        @test isnothing(result)
        @test cut == false
    end
end

# ────────────────────────────────────────────────────────────────────────────────────────
# update_inc_primal_sol! / _is_strictly_better
# ────────────────────────────────────────────────────────────────────────────────────────

function test_ip_update_incumbent_first_solution()
    @testset "[ip_management] update_inc_primal_sol! sets first incumbent" begin
        inst = random_gap_instance(1, 1; seed=14)
        ws = build_gap_context(inst)

        @test isnothing(ws.ip_incumbent)
        sol = Vertigo.ColGen.MasterIpPrimalSol(42.0, Tuple{MOI.VariableIndex,Int}[])
        update_inc_primal_sol!(ws, nothing, sol)
        @test !isnothing(ws.ip_incumbent)
        @test ws.ip_incumbent.obj_value ≈ 42.0
    end
end

function test_ip_update_incumbent_better_min()
    @testset "[ip_management] update_inc_primal_sol! accepts strictly better (min)" begin
        inst = random_gap_instance(1, 1; seed=15)
        ws = build_gap_context(inst)
        @test is_minimization(ws.decomp)

        update_inc_primal_sol!(ws, nothing, Vertigo.ColGen.MasterIpPrimalSol(50.0, Tuple{MOI.VariableIndex,Int}[]))
        update_inc_primal_sol!(ws, nothing, Vertigo.ColGen.MasterIpPrimalSol(40.0, Tuple{MOI.VariableIndex,Int}[]))
        @test ws.ip_incumbent.obj_value ≈ 40.0
    end
end

function test_ip_update_incumbent_worse_rejected_min()
    @testset "[ip_management] update_inc_primal_sol! rejects worse solution (min)" begin
        inst = random_gap_instance(1, 1; seed=16)
        ws = build_gap_context(inst)

        update_inc_primal_sol!(ws, nothing, Vertigo.ColGen.MasterIpPrimalSol(40.0, Tuple{MOI.VariableIndex,Int}[]))
        update_inc_primal_sol!(ws, nothing, Vertigo.ColGen.MasterIpPrimalSol(60.0, Tuple{MOI.VariableIndex,Int}[]))
        @test ws.ip_incumbent.obj_value ≈ 40.0
    end
end

function test_ip_is_strictly_better_max()
    @testset "[ip_management] _is_strictly_better minimization sense" begin
        # Use a max context: build it then verify sense
        inst = random_gap_instance(1, 1; seed=17)
        ws = build_gap_context(inst)  # GAP is minimization

        # Test the helper directly with manual sense logic
        sol_good = Vertigo.ColGen.MasterIpPrimalSol(100.0, Tuple{MOI.VariableIndex,Int}[])
        sol_bad  = Vertigo.ColGen.MasterIpPrimalSol(50.0, Tuple{MOI.VariableIndex,Int}[])

        # For minimization: lower is better
        @test Vertigo.ColGen._is_strictly_better(ws, sol_bad, sol_good) == true
        @test Vertigo.ColGen._is_strictly_better(ws, sol_good, sol_bad) == false

        # Equal values: not strictly better
        sol_eq = Vertigo.ColGen.MasterIpPrimalSol(50.0, Tuple{MOI.VariableIndex,Int}[])
        @test Vertigo.ColGen._is_strictly_better(ws, sol_bad, sol_eq) == false
    end
end

# ────────────────────────────────────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────────────────────────────────────

function test_ip_management()
    test_ip_project_integral_solution()
    test_ip_project_fractional_solution()
    test_ip_project_empty_pool()
    test_ip_project_missing_var_defaults_zero()
    test_ip_project_near_integer_within_tol()
    test_ip_project_multiplicity_greater_than_one()
    test_ip_project_integral_with_integer_pure_master()
    test_ip_project_fractional_integer_pure_master()
    test_ip_project_with_continuous_pure_master()
    test_ip_project_mixed_columns_and_pure_master()
    test_ip_project_objective_constant()
    test_ip_project_fractional_columns()
    test_ip_is_master_integral()
    test_ip_has_art_eq_active()
    test_ip_has_art_leq_active()
    test_ip_has_art_geq_active()
    test_ip_has_art_no_art_vars()
    test_ip_check_with_art_vars_active()
    test_ip_check_no_art_vars_integral()
    test_ip_check_no_art_vars_fractional()
    test_ip_update_incumbent_first_solution()
    test_ip_update_incumbent_better_min()
    test_ip_update_incumbent_worse_rejected_min()
    test_ip_is_strictly_better_max()
end
