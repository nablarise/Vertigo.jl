# Copyright (c) 2026 Nablarise. All rights reserved.
# Author: Guillaume Marques <guillaume@nablarise.com>
# SPDX-License-Identifier: MIT

"""
    _choose_simplex_from_basis!(optimizer)

Let the solver of the master choose between primal and dual simplex at each
solve, unless the user chose.

A column added to the master leaves its last basis primal feasible but not dual
feasible: primal simplex starts from it, while dual simplex, the default of
HiGHS, has to restore dual feasibility first. After branching it is the other
way round. Solvers other than HiGHS keep their own default.
"""
_choose_simplex_from_basis!(_optimizer) = nothing

function _choose_simplex_from_basis!(optimizer::MOI.Utilities.CachingOptimizer)
    return _choose_simplex_from_basis!(optimizer.optimizer)
end

function _choose_simplex_from_basis!(optimizer::MOI.Bridges.LazyBridgeOptimizer)
    return _choose_simplex_from_basis!(optimizer.model)
end

function _choose_simplex_from_basis!(optimizer::HiGHS.Optimizer)
    if !haskey(optimizer.options, "simplex_strategy")
        MOI.set(optimizer, MOI.RawOptimizerAttribute("simplex_strategy"), 0)
    end
    return nothing
end
