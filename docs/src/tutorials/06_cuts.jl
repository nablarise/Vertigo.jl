# # Cuts on the original variables
#
# A decomposition can lose a relation between blocks that the integer
# problem respects, and its bound is then weak. A cut restores that relation
# as an inequality on your variables; Vertigo adds the cuts your separator
# finds and runs column generation again. This tutorial assumes the
# [second one](02_branch_and_price.md).
#
# ## The problem
#
# A generalized assignment problem where machines must be opened, at a
# fixed cost, before they take tasks. Five machines, ten tasks; a task weighs
# the same on every machine. With ``y_k = 1`` when machine ``k`` is open:
#
# ```math
# \begin{aligned}
# \min\ & \sum_{k, t} c_{tk}\, x_{kt} + \sum_k f_k\, y_k \\
# \text{s.t.}\ & \sum_k x_{kt} = 1 && \text{for each task } t \\
# & \sum_t w_t\, x_{kt} \le Q_k\, y_k && \text{for each machine } k \\
# & x, y \text{ binary}
# \end{aligned}
# ```

# The model, an ordinary JuMP model; ``f_k`` is the opening cost of machine
# ``k``, ``Q_k`` its capacity, ``w_t`` the weight of task ``t``:
#
# ```@example
# using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "..", "models", "opening_costs.jl"), String))) # hide
# ```
#
# It lives with the data in `VertigoDoc`, the documentation's own module:

using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "..", "VertigoDoc.jl")) #hide
opening_data = VertigoDoc.opening_costs_data()
nothing #hide

# !!! details "The data (`VertigoDoc.opening_costs_data`)"
#     ```@example
#     using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "..", "data", "opening_costs.jl"), String))) # hide
#     ```
#
# Each machine, with its opening variable, is a block:

function decompose()
    model = VertigoDoc.opening_costs_model(opening_data)
    decomposition, _ = @dantzig_wolfe model begin
        x[k, _] => subproblem(k)
        y[k] => subproblem(k)
        assign[_] => master()
        knapsack[k] => subproblem(k)
    end
    return model, decomposition
end
nothing #hide

# ## The gap without cuts
#
# The root bound, and then a search of at most 50 nodes:

root_only = BranchCutPriceConfig(node_limit = 1, rmp_heuristic = false)
_, decomposition = decompose()
plain_root = run_branch_and_price(BranchCutPriceWorkspace(decomposition, root_only)).root_lp_value
@assert isapprox(plain_root, 396.2954; atol = 1e-3) #hide

_, decomposition = decompose()
plain = run_branch_and_price(
    BranchCutPriceWorkspace(decomposition, BranchCutPriceConfig(node_limit = 50)))
(plain_root, plain.status, plain.best_dual_bound)

# The root bound is about 396.3, and 50 nodes do not move it: the search
# stops at the node limit. The optimum is 440.55. The master can open
# fractions of machines whose capacities, added up, hold the ten tasks; no
# single machine's pricing problem sees that the *open* machines together
# must hold them.
#
# ## The cut
#
# Let ``W`` be the total weight of the tasks, and ``H`` the sets of machines
# whose capacities add up to at least ``W``. Any integer solution opens one
# set of ``H`` (or more). So for every ``\psi \ge 0`` with
# ``\sum_k \psi_k h_k \ge 1`` for all ``h \in H``, the inequality
#
# ```math
# \sum_k \psi_k\, y_k \ge 1
# ```
#
# is valid. Given the master's values ``\bar y``, the most violated one
# solves the LP ``\min \psi^\top \bar y`` over those ``\psi``; it is violated
# when its value is below 1. Here ``H`` is small enough to enumerate:

machines = eachindex(opening_data.capacity)
total_weight = sum(opening_data.weight)
H = [h for h in Iterators.product(fill(0:1, length(machines))...)
     if sum(h .* opening_data.capacity) >= total_weight]
length(H)

# The separation LP, built once:

separation = Model(HiGHS.Optimizer)
set_silent(separation)
@variable(separation, ψ[machines] >= 0)
@constraint(separation, [h in H], sum(ψ[k] * h[k] for k in machines) >= 1)

function most_violated(ȳ)
    @objective(separation, Min, sum(ȳ[k] * ψ[k] for k in machines))
    optimize!(separation)
    return objective_value(separation), value.(ψ)
end
nothing #hide

# On its own, on a hand-made point where every machine is half open, the
# cut is violated:

violation, coefficients = most_violated(fill(0.5, length(machines)))
@assert violation < 1 #hide
violation

# ## The separator
#
# Vertigo calls the separator with the master solution as a dictionary from
# your variables to their values — with `@dantzig_wolfe`, the keys are the
# JuMP `VariableRef`s. It returns the violated cuts as `SeparatedCut`s on
# the same keys, or none. A variable at zero may be missing from the
# dictionary, hence `get`:

function capacity_separator(y)
    return CustomCutSeparator() do values
        ȳ = [get(values, y[k], 0.0) for k in machines]
        violation, ψ_value = most_violated(ȳ)
        if violation >= 1 - 1e-6
            return SeparatedCut{VariableRef}[]
        end
        cut = Dict(y[k] => ψ_value[k] for k in machines)
        return [SeparatedCut{VariableRef}(cut, MOI.GreaterThan(1.0))]
    end
end
nothing #hide

# It goes in the configuration with `max_cut_rounds`, which is 0 by default:
# no separation. `min_gap_improvement = 0.0` keeps separating as long as
# cuts are found, even if the bound moves little.

model, decomposition = decompose()
with_cuts = BranchCutPriceConfig(
    separator = capacity_separator(model[:y]),
    max_cut_rounds = 20,
    min_gap_improvement = 0.0,
)
result = run_branch_and_price(BranchCutPriceWorkspace(decomposition, with_cuts))
@assert result.status == Vertigo.OPTIMAL #hide
@assert isapprox(result.incumbent.obj_value, 440.55; atol = 1e-3) #hide
@assert isapprox(result.root_lp_value, 440.395; atol = 1e-3) #hide
(result.status, result.root_lp_value, result.incumbent.obj_value)

# ## What changed
#
# The cuts raise the root bound from about 396.3 to 440.4, against an
# optimum of 440.55, and the search proves the optimum, where 50 nodes
# without cuts left the bound at 396.3. The node count is indicative:

result.nodes_explored

# Limits: the cuts must be linear in your variables (robust cuts); cuts on
# the columns, such as subset-row cuts, are not supported. Vertigo does not
# check that a cut is valid. How the rounds alternate with column
# generation, and when they stop, is on [Cut separation](@ref).
#
# Next, [starting from known solutions](07_external_solutions.md).
