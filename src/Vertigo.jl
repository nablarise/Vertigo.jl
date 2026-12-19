# Copyright (c) 2025 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

module Vertigo

# ── Reformulation (decomposition types) ──────────────────────────────────────
include("Reformulation/Reformulation.jl")
using .Reformulation

# ── Column generation algorithm ───────────────────────────────────────────────
include("ColGen/ColGen.jl")
using .ColGen

# ── Pricers ───────────────────────────────────────────────────────────────────
include("Pricers/Pricers.jl")
using .Pricers

# ── MOI model state tracker ───────────────────────────────────────────────────
include("MathOptState/MathOptState.jl")
using .MathOptState

# ── General-purpose tree search ───────────────────────────────────────────────
include("TreeSearch/TreeSearch.jl")
using .TreeSearch

# ── Branching strategies ──────────────────────────────────────────────────────
include("Branching/Branching.jl")
using .Branching

# ── Branch-cut-price ──────────────────────────────────────────────────────────
include("BranchCutPrice/BranchCutPrice.jl")
using .BranchCutPrice

# ── Decomposition Modeling Language ───────────────────────────────────────────
include("DML/DML.jl")
using .DML

# ── MOI optimizer ─────────────────────────────────────────────────────────────
include("MoiOptimizer/MoiOptimizer.jl")
# Not exported, like the optimizer of any solver: `Vertigo.Optimizer`.
using .MoiOptimizer: Optimizer

# ── Public API ────────────────────────────────────────────────────────────────

# DML (Decomposition Modeling Language)
export @dantzig_wolfe, dantzig_wolfe_decomposition
export dantzig_wolfe_subproblem, dantzig_wolfe_master, dantzig_wolfe_setup
export identical

# Decomposition builder
export PricingSubproblemId
export DWReformulation, DWReformulationBuilder
export add_subproblem!, add_sp_variable!, add_coupling_coefficient!
export add_setup_variable!
export add_mapping!, add_pure_master_variable!, add_pure_master_coupling!
export add_pure_master_mapping!
export add_coupling_constraint!, build

# MOI type wrappers
export TaggedCI, with_typed_ci

# Data structures
export ColumnPool

# Context and solver entry point
export ColGenConfig, ColGenWorkspace, ColGenLoggerWorkspace
export run_col_gen, run_column_generation, ColGenOutput
export ColGenStatus, optimal, master_infeasible, subproblem_infeasible, iteration_limit, ip_pruned, time_limit
export WentgesSmoothing, NoStabilization

# Pricers
export set_pricer!, KnapsackPricer
export OracleQuery, OracleAnswer

# Decomposition interface query functions
export subproblem_ids, subproblem_variables, subproblem_fixed_cost, convexity_bounds
export subproblem_variable_is_integer
export has_setup_variable
export coupling_constraints, is_minimization, original_cost, coupling_coefficients
export pure_master_variables, pure_master_cost, pure_master_bounds
export nonzero_entries, solution_value, subproblem_id
export has_column, record_column!, columns, columns_for_subproblem
export column_sp_id, column_original_cost, pricing_objective_value
export column_nonzero_entries

# MOI model accessors on DWReformulation
export master_model, sp_model, sp_models, set_models!
export convexity_ub_ci, convexity_lb_ci
export has_convexity_ub, has_convexity_lb
export convexity_ub_pairs, convexity_lb_pairs

# Branch-and-price
export BPEvaluator, BPOutput, BPStatus
export BranchCutPriceConfig, BranchCutPriceWorkspace
export run_branch_and_price
export TreeSearchLoggerContext

# Robust cut separation
export AbstractCutSeparator, SeparatedCut, separate, CustomCutSeparator

end # module Vertigo
