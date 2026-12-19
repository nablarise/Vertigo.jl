# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

"""
    MoiOptimizer

Branch-cut-and-price behind the interface of a MathOptInterface optimizer, so
that a JuMP model is solved and read as with any other solver.
"""
module MoiOptimizer

using JuMP: JuMP
using MathOptInterface
const MOI = MathOptInterface

using ..Reformulation
using ..Branching: bp_pool
using ..BranchCutPrice: BranchCutPrice, BPOutput, BPStatus,
    BranchCutPriceConfig, BranchCutPriceWorkspace, run_branch_and_price
using ..DML: DML

include("optimizer.jl")

export Optimizer

end # module MoiOptimizer
