# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

"""
    Pricers

Ready-made pricers for common subproblems. A pricer takes the place of the
subproblem model in `sp_models(decomp)`: column generation writes the reduced
costs into it with `MOI.set` and calls it instead of the solver.
"""
module Pricers

using MathOptInterface
const MOI = MathOptInterface

using ..Reformulation
using ..ColGen: ColGenWorkspace, ExactStage, PricingSubproblem,
    PricingPrimalSolution, PricingSolution, moi_pricing_sp
import ..ColGen: get_pricing_subprob_optimizer, optimize_pricing_problem!

# Column generation replaces the whole objective of a subproblem at once.
function _write_costs!(pricer, objective)
    fill!(pricer.costs, 0.0)
    for term in objective.terms
        pricer.costs[pricer.position[term.variable]] += term.coefficient
    end
    return nothing
end

include("knapsack.jl")

export KnapsackPricer

end # module Pricers
