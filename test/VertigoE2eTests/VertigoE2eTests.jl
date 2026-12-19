# Copyright (c) 2025 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

module VertigoE2eTests

using Test
using Random
using JuMP
using HiGHS
using MathOptInterface
using ZipFile
const MOI = MathOptInterface

using Vertigo
using Vertigo.Branching: MultiPhaseStrongBranching, CGProbePhase

include("gap_decomposition.jl")

# ────────────────────────────────────────────────────────────────────────────────────────
# Column generation e2e tests
# ────────────────────────────────────────────────────────────────────────────────────────

include("test_column_generation_e2e.jl")

# ────────────────────────────────────────────────────────────────────────────────────────
# Branch-and-price e2e tests
# ────────────────────────────────────────────────────────────────────────────────────────

include("test_branch_and_price_e2e.jl")

# ────────────────────────────────────────────────────────────────────────────────────────
# DML e2e tests
# ────────────────────────────────────────────────────────────────────────────────────────

include("test_dml_e2e.jl")

# ────────────────────────────────────────────────────────────────────────────────────────
# Branch-cut-price with cuts e2e tests
# ────────────────────────────────────────────────────────────────────────────────────────

include("test_cut_col_gen_e2e.jl")

# ────────────────────────────────────────────────────────────────────────────────────────
# Time limit e2e tests
# ────────────────────────────────────────────────────────────────────────────────────────

include("test_time_limit_e2e.jl")
include("test_artificial_vars_e2e.jl")
include("test_dual_bound_e2e.jl")
include("test_pricing_optimization_e2e.jl")
include("test_setup_variable_e2e.jl")
include("test_knapsack_pricer_e2e.jl")
include("test_oracle_pricer_e2e.jl")
include("test_subgradient_e2e.jl")
include("test_lot_sizing_e2e.jl")

# ────────────────────────────────────────────────────────────────────────────────────────
# ────────────────────────────────────────────────────────────────────────────────────────
# MOI optimizer e2e tests
# ────────────────────────────────────────────────────────────────────────────────────────

include("test_optimizer_e2e.jl")

# ────────────────────────────────────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────────────────────────────────────

function run()
    test_column_generation_e2e()
    test_bp_gap_a_instances()
    test_dml_e2e()
    test_cut_col_gen_e2e()
    test_time_limit_e2e()
    test_dual_bound_e2e()
    test_artificial_vars_e2e()
    test_pricing_optimization_e2e()
    test_setup_variable_e2e()
    test_knapsack_pricer_e2e()
    test_oracle_pricer_e2e()
    test_subgradient_e2e()
    test_lot_sizing_e2e()
    test_optimizer_e2e()
end

end # module VertigoE2eTests
