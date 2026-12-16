# Copyright (c) 2025 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

module VertigoUnitTests

using Test
using Random
using JuMP
using HiGHS
using MathOptInterface
const MOI = MathOptInterface

using Vertigo
using Vertigo.ColGen: MasterPrimalSolution, PrimalMoiSolution,
    check_primal_ip_feasibility!, update_inc_primal_sol!, Phase0, Phase1, Phase2,
    get_column_sp_id, get_column_cost, get_column_solution
using Vertigo.TreeSearch
using Vertigo.MathOptState
using Vertigo.Reformulation: get_primal_solution
using Vertigo.Branching: find_fractional_variables,
    BranchingCandidate, MostFractionalRule, LeastFractionalRule,
    select_candidates, MostFractionalBranching, select_branching_variable,
    bp_master_model, most_fractional_original_variable
using Vertigo.BranchCutPrice: _check_rmp_ip_objective

# ────────────────────────────────────────────────────────────────────────────────────────
# GAP Instance helpers
# ────────────────────────────────────────────────────────────────────────────────────────

struct GAPInstance
    n_machines::Int
    n_tasks::Int
    cost::Matrix{Float64}      # cost[k,t]
    weight::Matrix{Float64}    # weight[k,t]
    capacity::Vector{Float64}  # capacity[k]
end

function random_gap_instance(n_machines, n_tasks; seed=42)
    rng = Random.MersenneTwister(seed)
    cost = rand(rng, 1:20, n_machines, n_tasks) .* 1.0
    weight = rand(rng, 1:5, n_machines, n_tasks) .* 1.0
    capacity = [ceil(0.7 * sum(weight[k, :])) for k in 1:n_machines]
    return GAPInstance(n_machines, n_tasks, cost, weight, capacity)
end

"""
    fractional_root_gap_instance() -> GAPInstance

A GAP instance whose root master LP only has fractional optimal solutions: its
value is 22.5 while every cost is an integer. The integer optimum is 23. Both
come from an LP and an IP over all the feasible columns, listed exhaustively.
"""
function fractional_root_gap_instance()
    cost = [7.0 4 8 2 6; 4 9 6 3 4]
    weight = [2.0 1 2 5 2; 1 3 5 4 4]
    return GAPInstance(2, 5, cost, weight, [6.0, 9.0])
end

# ────────────────────────────────────────────────────────────────────────────────────────
# Build ColGenWorkspace for a GAP instance
# ────────────────────────────────────────────────────────────────────────────────────────

"""
    build_gap_decomp(inst) -> DWReformulation

Build the Dantzig–Wolfe decomposition for the given GAP instance.

The master model contains:
  - Assignment coupling constraints: Σₖ xₖₜ = 1 for each task t (EqualTo)
  - Convexity constraints: Σλ ≥ 0 (GreaterThan) and Σλ ≤ 1 (LessThan) per machine

Each subproblem is a binary knapsack for one machine.
"""
function build_gap_decomp(inst::GAPInstance)
    K = 1:inst.n_machines
    T = 1:inst.n_tasks

    # ── Master model ──────────────────────────────────────────────────────────
    master_jump = Model(HiGHS.Optimizer)
    set_silent(master_jump)

    @constraint(master_jump, assignment[t in T], 0 == 1)   # coupling: = 1
    @constraint(master_jump, conv_lb[k in K], 0 >= 0)      # Σλ ≥ 0
    @constraint(master_jump, conv_ub[k in K], 0 <= 1)      # Σλ ≤ 1
    @objective(master_jump, Min, 0)

    master_model = backend(master_jump)

    # ── Subproblem models ─────────────────────────────────────────────────────
    sp_models = Dict{PricingSubproblemId,Any}()
    sp_var_indices = Dict{PricingSubproblemId,Vector{MOI.VariableIndex}}()

    for k in K
        sp_jump = Model(HiGHS.Optimizer)
        set_silent(sp_jump)

        @variable(sp_jump, z[t in T], Bin)
        @constraint(sp_jump, sum(inst.weight[k, t] * z[t] for t in T) <= inst.capacity[k])
        @objective(sp_jump, Min, sum(inst.cost[k, t] * z[t] for t in T))

        sp_models[PricingSubproblemId(k)] = backend(sp_jump)
        sp_var_indices[PricingSubproblemId(k)] = [index(z[t]) for t in T]
    end

    # ── Build Decomposition ───────────────────────────────────────────────────
    builder = DWReformulationBuilder{Tuple{Int,Int}}(minimize=true)

    for k in K
        add_subproblem!(builder, PricingSubproblemId(k), 0.0, 0.0, 1.0)
    end

    for k in K
        for t in T
            sp_var = sp_var_indices[PricingSubproblemId(k)][t]
            add_sp_variable!(builder, PricingSubproblemId(k), sp_var, inst.cost[k, t])
            cstr_idx = index(assignment[t])
            add_coupling_coefficient!(builder, PricingSubproblemId(k), sp_var, cstr_idx, 1.0)
            add_mapping!(builder, (k, t), PricingSubproblemId(k), sp_var)
        end
    end

    for t in T
        add_coupling_constraint!(builder, index(assignment[t]), 1.0)
    end

    decomp = build(builder)

    # ── Convexity constraint indices ──────────────────────────────────────────
    conv_ub_map = Dict{PricingSubproblemId,TaggedCI}(PricingSubproblemId(k) => TaggedCI(index(conv_ub[k])) for k in K)
    conv_lb_map = Dict{PricingSubproblemId,TaggedCI}(PricingSubproblemId(k) => TaggedCI(index(conv_lb[k])) for k in K)

    set_models!(decomp, master_model, sp_models, conv_ub_map, conv_lb_map)

    return decomp
end

"""
    build_gap_context(inst; max_cg_iterations=1000) -> ColGenWorkspace

Build a `ColGenWorkspace` for a GAP instance. Convenience for CG-only
unit tests; thin wrapper around [`build_gap_decomp`](@ref).
"""
function build_gap_context(inst::GAPInstance; max_cg_iterations::Int=1000)
    decomp = build_gap_decomp(inst)
    config = ColGenConfig(max_cg_iterations=max_cg_iterations)
    return ColGenWorkspace(decomp, ColumnPool(),
        Dict{TaggedCI,Tuple{MOI.VariableIndex,MOI.VariableIndex}}(),
        Dict{TaggedCI,MOI.VariableIndex}(),
        Dict{TaggedCI,MOI.VariableIndex}(),
        config
    )
end

"""
    build_pure_master_y_decomp(set_bounds!; sense) -> DWReformulation

Decompose a GAP with two machines and three tasks whose only pure master
variable `y` has cost 3 and coefficient 1 in each of the three `assign`
constraints: with every `assign` dual at `π`, its reduced cost is `3 - 3π`.
`set_bounds!(y)` sets the bounds of `y`, which is free otherwise. The sense
is a minimization by default.
"""
function build_pure_master_y_decomp(set_bounds!; sense=MOI.MIN_SENSE)
    model = Model()
    @variable(model, x[k in 1:2, t in 1:3], Bin)
    @variable(model, y)
    set_bounds!(y)
    @constraint(model, assign[t in 1:3], sum(x[k, t] for k in 1:2) + y >= 1)
    @constraint(model, knapsack[k in 1:2], sum(x[k, t] for t in 1:3) <= 2)
    @objective(model, sense, sum(x) + 3y)
    decomp, _ = @dantzig_wolfe model begin
        x[k, _] => subproblem(k)
        y => master()
        assign[_] => master()
        knapsack[k] => subproblem(k)
    end
    return decomp
end

# Reformulation
include("reformulation/test_interface.jl")

# ColGen
include("colgen/test_gap.jl")
include("colgen/ip_management_tests.jl")
include("colgen/test_stabilization.jl")
include("colgen/test_reduced_costs.jl")
include("colgen/test_setup_reformulation.jl")
include("colgen/test_insert_columns.jl")
include("colgen/test_build_cut_saf.jl")
include("colgen/test_column_pool.jl")
include("colgen/test_max_cg_iterations.jl")
include("colgen/test_dual_bounds.jl")
include("colgen/test_pricing_optimization.jl")
include("pricers/test_knapsack.jl")
include("pricers/test_oracle.jl")
include("colgen/test_subgradient.jl")

# TreeSearch
include("treesearch/test_node.jl")
include("treesearch/test_search_loop.jl")
include("treesearch/test_strategies.jl")
include("treesearch/test_tree_search_logger.jl")

# MathOptState
include("mathoptstate/test_helpers.jl")
include("mathoptstate/test_local_cut_tracker.jl")
include("mathoptstate/test_lp_basis_tracker.jl")
include("mathoptstate/test_column_tracker.jl")
include("mathoptstate/test_cut_pool_tracker.jl")

# Branching
include("branching/test_branching_strategy.jl")
include("branching/test_lp_probe.jl")
include("branching/test_strong_branching.jl")
include("branching/test_pseudocosts.jl")
include("branching/test_kernel.jl")
include("branching/test_branching_logger.jl")

# BranchCutPrice
include("branchcutprice/test_branch_and_price.jl")
include("branchcutprice/test_rmp_heuristic.jl")
include("branchcutprice/test_cut_separation.jl")
include("branchcutprice/test_external_solution.jl")

# DML
include("dml/test_dml.jl")
include("dml/test_identical.jl")

# ────────────────────────────────────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────────────────────────────────────

function run()
    test_reformulation_pure_master_contribution()
    test_reformulation_pure_master_contribution_max()
    test_gap_decomposition_builder()
    test_gap_column_pool_populated()
    test_gap_lp_dual_bound_matches_primal()
    test_ip_management()
    test_treesearch_node()
    test_treesearch_search_loop()
    test_treesearch_strategies()
    test_tree_search_logger()
    test_local_cut_tracker()
    test_lp_basis_tracker()
    test_column_tracker()
    test_cut_pool_tracker()
    test_max_cg_iterations()
    test_colgen_dual_bound_pure_master_without_upper_bound()
    test_colgen_dual_bound_fixed_pure_master()
    test_colgen_pricing_optimization_optional_subproblem()
    test_knapsack_pricer()
    test_oracle_pricer()
    test_subgradient()
    test_colgen_pricing_optimization_dual_bound()
    test_branching_strategy()
    test_lp_probe()
    test_strong_branching()
    test_pseudocosts()
    test_kernel()
    test_branching_logger()
    test_branch_and_price()
    test_rmp_heuristic()
    test_cut_separation()
    test_external_solution()
    test_stabilization()
    test_reduced_costs()
    test_setup_reformulation()
    test_insert_columns()
    test_build_cut_saf()
    test_column_pool()
    test_dml()
    test_identical()
end

end # module VertigoUnitTests
