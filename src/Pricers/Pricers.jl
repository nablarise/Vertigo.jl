# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

"""
    Pricers

Ready-made pricers for common subproblems. A pricer takes the place of the
subproblem model in `sp_models(decomp)`: column generation writes the reduced
costs into it with `MOI.modify` and calls it instead of the solver.
"""
module Pricers

using MathOptInterface
const MOI = MathOptInterface

using ..Reformulation
using ..ColGen: ColGenWorkspace, ExactStage, PricingSubproblem,
    PricingPrimalSolution, PricingSolution, moi_pricing_sp
import ..ColGen: get_pricing_subprob_optimizer, optimize_pricing_problem!

include("knapsack.jl")

export KnapsackPricer

end # module Pricers
