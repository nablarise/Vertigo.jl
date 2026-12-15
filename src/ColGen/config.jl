# Copyright (c) 2026 Nablarise. All rights reserved.
# Originally created by: Guillaume Marques <guillaume@nablarise.com>
# Project: Vertigo.jl
# Date: 2026-04
# Generated with: Claude Opus 4.6
# SPDX-License-Identifier: MIT

"""
    ColGenConfig

Plain data holder for user-defined column generation parameters.
Cheap to construct, copy, and compare.

# Fields
- `smoothing_alpha`: Wentges smoothing coefficient (0.0 = no smoothing).
- `max_cg_iterations`: hard limit on CG iterations per phase.
- `max_misprice_iterations`: hard cap on misprice iterations per CG
  iteration (default: 10).
- `subgradient_iterations`: maximum number of iterations whose dual values
  come from a subgradient method instead of the master LP (default: 0). They
  open the first run of a workspace and stop once the dual bound stalls. The
  master LP then takes over with the columns generated so far, and converges
  to the same value. It saves master LP solves but prices more: use it when
  pricing is fast compared to the master LP.
  It needs finite bounds on the pure master variables and finite upper
  multiplicities.
- `silent`: if `true`, skip logging (default: `false`).
- `time_limit`: wall-clock limit in seconds of one column generation run
  (default: `Inf`). It is checked between iterations, so a running
  pricing or master solve is not interrupted.
"""
struct ColGenConfig
    smoothing_alpha::Float64
    max_cg_iterations::Int
    max_misprice_iterations::Int
    subgradient_iterations::Int
    silent::Bool
    time_limit::Float64
    function ColGenConfig(;
        smoothing_alpha::Float64 = 0.0,
        max_cg_iterations::Int = 1000,
        max_misprice_iterations::Int = 10,
        subgradient_iterations::Int = 0,
        silent::Bool = false,
        time_limit::Float64 = Inf
    )
        new(smoothing_alpha, max_cg_iterations,
            max_misprice_iterations, subgradient_iterations,
            silent, time_limit)
    end
end
