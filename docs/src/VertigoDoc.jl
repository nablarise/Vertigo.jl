# The models and datasets of the documentation. Pages call them by name,
# `VertigoDoc.small_gap()`, `VertigoDoc.gap_model(data)`, so that every page
# solves the same problems. This module is not part of Vertigo.
module VertigoDoc

using JuMP, HiGHS

include(joinpath("models", "gap_model.jl"))
include(joinpath("models", "opening_costs.jl"))

const DATA = joinpath(@__DIR__, "data")

# Read a GAP instance in the OR-Library format: the number of machines m and of
# tasks n, then the m×n costs, the m×n weights and the m capacities, as one
# stream of integers.
function read_gap(path)
    numbers = parse.(Int, split(read(path, String)))
    m, n = numbers[1], numbers[2]
    cost = permutedims(reshape(numbers[3:2+m*n], n, m))
    weight = permutedims(reshape(numbers[3+m*n:2+2*m*n], n, m))
    capacity = numbers[3+2*m*n:2+2*m*n+m]
    return (; cost, weight, capacity)
end

# Two machines, seven tasks.
small_gap() = read_gap(joinpath(DATA, "small_gap.txt"))

# Instance a10100 of the OR-Library class A: 10 machines, 100 tasks.
# `make.jl` extracts it from test/data/gap/gap_a.zip.
a10100() = read_gap(joinpath(DATA, "a10100"))

include(joinpath("data", "opening_costs.jl"))

end
