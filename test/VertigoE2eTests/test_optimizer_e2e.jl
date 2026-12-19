# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

const OPTIMIZER_COST = [3.0 1 4; 2 5 1]

# Two machines, three tasks, at most `capacity` tasks per machine. With a
# capacity of 2, the best machine of each task is feasible:
# - in minimization, tasks 1 and 3 on machine 2, task 2 on machine 1: 2 + 1 + 1 = 4
# - in maximization, tasks 1 and 3 on machine 1, task 2 on machine 2: 3 + 5 + 4 = 12
function _small_assignment_model(; sense = MOI.MIN_SENSE, capacity = 2, model = Model())
    @variable(model, x[k in 1:2, t in 1:3], Bin)
    @constraint(model, assign[t in 1:3], sum(x[k, t] for k in 1:2) == 1)
    @constraint(model, knapsack[k in 1:2], sum(x[k, t] for t in 1:3) <= capacity)
    @objective(model, sense, sum(OPTIMIZER_COST[k, t] * x[k, t] for k in 1:2, t in 1:3))
    return model
end

function _decompose_small_assignment(model)
    decomp, _ = @dantzig_wolfe model begin
        x[k, _] => subproblem(k)
        assign[_] => master()
        knapsack[k] => subproblem(k)
    end
    return decomp
end

function test_optimizer_reads_solution_through_jump()
    for (name, sense, objective, assignment) in [
        ("minimization", MOI.MIN_SENSE, 4.0, [0.0 1 0; 1 0 1]),
        ("maximization", MOI.MAX_SENSE, 12.0, [1.0 0 1; 0 1 0]),
    ]
        @testset "[optimizer] JuMP reads the solution, $name" begin
            model = _small_assignment_model(; sense)
            decomp = _decompose_small_assignment(model)
            set_optimizer(model, Vertigo.Optimizer(decomp, HiGHS.Optimizer, BranchCutPriceConfig()))
            optimize!(model)
            @test termination_status(model) == MOI.OPTIMAL
            @test primal_status(model) == MOI.FEASIBLE_POINT
            @test objective_value(model) ≈ objective atol = 1e-6
            @test objective_bound(model) ≈ objective atol = 1e-6
            @test value.(model[:x]) ≈ assignment atol = 1e-6
            @test value(objective_function(model)) ≈ objective atol = 1e-6
            @test value.(model[:assign]) ≈ ones(3) atol = 1e-6
            @test solver_name(model) == "Vertigo"
        end
    end
end

# One task per machine, and a task left out costs 10. Leaving out task 1 costs
# 10 + 1 + 1 = 12, task 2 at least 10 + 3 + 1 = 14, task 3 at least 10 + 1 + 2 = 13.
function test_optimizer_pure_master_variables()
    @testset "[optimizer] pure master variables" begin
        model = _small_assignment_model(; capacity = 1)
        @variable(model, u[t in 1:3], Bin)
        for t in 1:3
            set_normalized_coefficient(model[:assign][t], u[t], 1.0)
        end
        set_objective_coefficient.(model, u, 10.0)
        decomp, _ = @dantzig_wolfe model begin
            x[k, _] => subproblem(k)
            u[_] => master()
            assign[_] => master()
            knapsack[k] => subproblem(k)
        end
        set_optimizer(model, Vertigo.Optimizer(decomp, HiGHS.Optimizer, BranchCutPriceConfig()))
        optimize!(model)
        @test termination_status(model) == MOI.OPTIMAL
        @test objective_value(model) ≈ 12.0 atol = 1e-6
        @test value.(u) ≈ [1.0, 0, 0] atol = 1e-6
        @test value.(model[:x]) ≈ [0.0 1 0; 0 0 1] atol = 1e-6
    end
end

function test_optimizer_statuses()
    @testset "[optimizer] before optimize!" begin
        decomp = _decompose_small_assignment(_small_assignment_model())
        optimizer = Vertigo.Optimizer(decomp, HiGHS.Optimizer, BranchCutPriceConfig())
        @test MOI.get(optimizer, MOI.TerminationStatus()) == MOI.OPTIMIZE_NOT_CALLED
        @test MOI.get(optimizer, MOI.PrimalStatus()) == MOI.NO_SOLUTION
        @test_throws MOI.ResultIndexBoundsError MOI.get(optimizer, MOI.ObjectiveValue())
        @test_throws MOI.GetAttributeNotAllowed MOI.get(optimizer, MOI.ObjectiveBound())
    end
    # With a capacity of 1, there is room for two of the three tasks.
    for (name, capacity, config, status) in [
        ("infeasible", 1, BranchCutPriceConfig(), MOI.INFEASIBLE),
        ("node limit", 2, BranchCutPriceConfig(node_limit = 0), MOI.NODE_LIMIT),
        ("time limit", 2, BranchCutPriceConfig(time_limit = 0.0), MOI.TIME_LIMIT),
    ]
        @testset "[optimizer] $name" begin
            model = _small_assignment_model(; capacity)
            set_optimizer(model, Vertigo.Optimizer(_decompose_small_assignment(model), HiGHS.Optimizer, config))
            optimize!(model)
            @test termination_status(model) == status
            @test result_count(model) == 0
            @test primal_status(model) == MOI.NO_SOLUTION
        end
    end
end

function test_optimizer_refuses_changed_model()
    changes = [
        "new constraint" => m -> @constraint(m, m[:x][1, 1] + m[:x][1, 2] <= 1),
        "fixed variable" => m -> fix(m[:x][1, 1], 1.0; force = true),
        "new right-hand side" => m -> set_normalized_rhs(m[:knapsack][1], 1.0),
        "new coefficient" =>
            m -> set_normalized_coefficient(m[:knapsack][1], m[:x][1, 1], 2.0),
        "new cost" => m -> set_objective_coefficient(m, m[:x][1, 1], 7.0),
        "new sense" => m -> set_objective_sense(m, MOI.MAX_SENSE),
    ]
    for (name, change!) in changes
        @testset "[optimizer] changed after the decomposition: $name" begin
            model = _small_assignment_model()
            decomp = _decompose_small_assignment(model)
            change!(model)
            set_optimizer(model, Vertigo.Optimizer(decomp, HiGHS.Optimizer, BranchCutPriceConfig()))
            @test_throws "changed after it was decomposed" optimize!(model)
        end
        @testset "[optimizer] changed after the optimizer: $name" begin
            model = _small_assignment_model()
            decomp = _decompose_small_assignment(model)
            set_optimizer(model, Vertigo.Optimizer(decomp, HiGHS.Optimizer, BranchCutPriceConfig()))
            change!(model)
            @test_throws "changed after it was decomposed" optimize!(model)
        end
    end
end

function test_optimizer_solves_once()
    @testset "[optimizer] second optimize! throws" begin
        model = _small_assignment_model()
        decomp = _decompose_small_assignment(model)
        set_optimizer(model, Vertigo.Optimizer(decomp, HiGHS.Optimizer, BranchCutPriceConfig()))
        optimize!(model)
        @test_throws "already run" optimize!(model)
    end
    @testset "[optimizer] the model can be decomposed and solved again" begin
        model = _small_assignment_model()
        for _ in 1:2
            decomp = _decompose_small_assignment(model)
            set_optimizer(model, Vertigo.Optimizer(decomp, HiGHS.Optimizer, BranchCutPriceConfig()))
            optimize!(model)
            @test termination_status(model) == MOI.OPTIMAL
            @test objective_value(model) ≈ 4.0 atol = 1e-6
        end
    end
    @testset "[optimizer] a decomposition in use keeps its solvers" begin
        model = _small_assignment_model(; model = Model(HiGHS.Optimizer))
        decomp = _decompose_small_assignment(model)
        workspace = BranchCutPriceWorkspace(decomp, BranchCutPriceConfig())
        master = master_model(decomp)
        @test_throws "already has a workspace" Vertigo.Optimizer(
            decomp, HiGHS.Optimizer, BranchCutPriceConfig()
        )
        @test master_model(decomp) === master
        @test run_branch_and_price(workspace).incumbent.obj_value ≈ 4.0 atol = 1e-6
    end
end

function test_optimizer_sub_optimizer()
    @testset "[optimizer] nothing keeps the solvers of the models" begin
        model = _small_assignment_model(; model = Model(HiGHS.Optimizer))
        decomp = _decompose_small_assignment(model)
        master = master_model(decomp)
        set_optimizer(model, Vertigo.Optimizer(decomp, nothing, BranchCutPriceConfig()))
        @test master_model(decomp) === master
        optimize!(model)
        @test objective_value(model) ≈ 4.0 atol = 1e-6
    end
    @testset "[optimizer] sub_optimizer replaces the solvers, keeps the parameters" begin
        model = _small_assignment_model(; model = Model(HiGHS.Optimizer))
        decomp = _decompose_small_assignment(model)
        MOI.set(master_model(decomp), MOI.TimeLimitSec(), 123.0)
        sub_optimizer = optimizer_with_attributes(HiGHS.Optimizer, "threads" => 1)
        set_optimizer(model, Vertigo.Optimizer(decomp, sub_optimizer, BranchCutPriceConfig()))
        models = [master_model(decomp); collect(values(sp_models(decomp)))]
        @test MOI.get(master_model(decomp), MOI.TimeLimitSec()) == 123.0
        @test all(m -> MOI.get(m, MOI.Silent()), models)
        @test all(m -> MOI.get(m, MOI.RawOptimizerAttribute("threads")) == 1, models)
    end
    @testset "[optimizer] pricers are kept" begin
        model = _small_assignment_model()
        decomp = _decompose_small_assignment(model)
        for id in subproblem_ids(decomp)
            set_pricer!(decomp, id, KnapsackPricer(decomp, id))
        end
        set_optimizer(model, Vertigo.Optimizer(decomp, HiGHS.Optimizer, BranchCutPriceConfig()))
        @test all(p -> p isa KnapsackPricer, values(sp_models(decomp)))
        optimize!(model)
        @test objective_value(model) ≈ 4.0 atol = 1e-6
        @test value.(model[:x]) ≈ [0.0 1 0; 1 0 1] atol = 1e-6
    end
    @testset "[optimizer] a model without a cache cannot change solver" begin
        decomp = _decompose_small_assignment(_small_assignment_model())
        decomp.master_model = HiGHS.Optimizer()
        @test_throws ArgumentError Vertigo.Optimizer(
            decomp, HiGHS.Optimizer, BranchCutPriceConfig()
        )
    end
end

function test_optimizer_set_optimizer()
    @testset "[optimizer] the constructor leaves the model alone" begin
        model = _small_assignment_model(; model = Model(HiGHS.Optimizer))
        decomp = _decompose_small_assignment(model)
        optimizer = Vertigo.Optimizer(decomp, HiGHS.Optimizer, BranchCutPriceConfig())
        @test solver_name(model) == "HiGHS"
        set_optimizer(model, optimizer)
        @test solver_name(model) == "Vertigo"
    end
    @testset "[optimizer] set_optimizer refuses another model" begin
        decomp = _decompose_small_assignment(_small_assignment_model())
        optimizer = Vertigo.Optimizer(decomp, HiGHS.Optimizer, BranchCutPriceConfig())
        @test_throws "another model" set_optimizer(_small_assignment_model(), optimizer)
    end
    @testset "[optimizer] set_optimizer refuses a decomposition built by hand" begin
        decomp = _build_small_assignment_by_hand()
        optimizer = Vertigo.Optimizer(decomp, HiGHS.Optimizer, BranchCutPriceConfig())
        @test_throws "another model" set_optimizer(Model(), optimizer)
    end
end

# Two items, one per bin: two bins.
function test_optimizer_identical_copies()
    @testset "[optimizer] a variable of identical copies has no single value" begin
        K = identical(:bins, 3)
        model = Model()
        @variable(model, x[k in K, i in 1:2], Bin)
        @variable(model, y[k in K], Bin)
        @constraint(model, cover[i in 1:2], sum(x[k, i] for k in K) == 1)
        @constraint(model, load[k in K], sum(x[k, i] for i in 1:2) <= y[k])
        @objective(model, Min, sum(y[k] for k in K))
        decomp, _ = @dantzig_wolfe model begin
            x[k, _] => subproblem(k)
            y[k] => setup(k)
            cover[_] => master()
            load[k] => subproblem(k)
        end
        set_optimizer(model, Vertigo.Optimizer(decomp, HiGHS.Optimizer, BranchCutPriceConfig()))
        optimize!(model)
        @test termination_status(model) == MOI.OPTIMAL
        @test objective_value(model) ≈ 2.0 atol = 1e-6
        @test_throws "identical copies" value(x[K, 1])
    end
end

# The keys of this decomposition are (machine, task) tuples.
function test_optimizer_decomposition_without_jump_model()
    @testset "[optimizer] decomposition built by hand" begin
        decomp = _build_small_assignment_by_hand()
        optimizer = Vertigo.Optimizer(decomp, HiGHS.Optimizer, BranchCutPriceConfig())
        MOI.optimize!(optimizer)
        @test MOI.get(optimizer, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(optimizer, MOI.ObjectiveValue()) ≈ 4.0 atol = 1e-6
        values = [MOI.get(optimizer, MOI.VariablePrimal(), (k, t)) for k in 1:2, t in 1:3]
        @test values ≈ [0.0 1 0; 1 0 1] atol = 1e-6
        @test_throws "not a variable of the decomposition" MOI.get(
            optimizer, MOI.VariablePrimal(), (3, 1)
        )
    end
end

function _build_small_assignment_by_hand()
    master = Model()
    set_silent(master)
    @constraint(master, assign[t in 1:3], 0 == 1)
    @constraint(master, lower[k in 1:2], 0 >= 0)
    @constraint(master, upper[k in 1:2], 0 <= 1)
    @objective(master, Min, 0)
    builder = DWReformulationBuilder{Tuple{Int,Int}}(minimize = true)
    subproblems = Dict{PricingSubproblemId,Any}()
    for k in 1:2
        id = PricingSubproblemId(k)
        sp = Model()
        set_silent(sp)
        @variable(sp, z[t in 1:3], Bin)
        @constraint(sp, sum(z) <= 2)
        subproblems[id] = backend(sp)
        add_subproblem!(builder, id, 0.0, 0.0, 1.0)
        for t in 1:3
            add_sp_variable!(builder, id, index(z[t]), OPTIMIZER_COST[k, t])
            add_coupling_coefficient!(builder, id, index(z[t]), index(assign[t]), 1.0)
            add_mapping!(builder, (k, t), id, index(z[t]))
        end
    end
    for t in 1:3
        add_coupling_constraint!(builder, index(assign[t]), 1.0)
    end
    decomp = build(builder)
    set_models!(decomp, backend(master), subproblems,
        Dict(PricingSubproblemId(k) => TaggedCI(index(upper[k])) for k in 1:2),
        Dict(PricingSubproblemId(k) => TaggedCI(index(lower[k])) for k in 1:2))
    return decomp
end

function test_optimizer_e2e()
    test_optimizer_reads_solution_through_jump()
    test_optimizer_pure_master_variables()
    test_optimizer_statuses()
    test_optimizer_refuses_changed_model()
    test_optimizer_solves_once()
    test_optimizer_sub_optimizer()
    test_optimizer_set_optimizer()
    test_optimizer_identical_copies()
    test_optimizer_decomposition_without_jump_model()
end
