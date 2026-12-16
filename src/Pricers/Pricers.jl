# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

"""
    Pricers

Pricers that replace the solver on a subproblem: ready-made ones for common
subproblems, and the user's own functions. A pricer set with
[`set_pricer!`](@ref) takes the place of the subproblem model: column
generation writes the reduced costs into it with `MOI.set` and calls it
instead of the solver.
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

"""
    set_pricer!(decomp, sp_id, pricer)

Price the subproblem `sp_id` with `pricer`, such as a [`KnapsackPricer`](@ref),
instead of its model.

Throws an `ArgumentError` if `decomp` has no subproblem `sp_id`.
"""
function set_pricer!(decomp::AbstractDecomposition, sp_id::PricingSubproblemId, pricer)
    if !(sp_id in subproblem_ids(decomp))
        throw(ArgumentError("set_pricer!: the decomposition has no subproblem $sp_id."))
    end
    sp_models(decomp)[sp_id] = pricer
    return nothing
end

include("knapsack.jl")
include("oracle.jl")

export set_pricer!
export KnapsackPricer
export OracleQuery, OracleAnswer

end # module Pricers
