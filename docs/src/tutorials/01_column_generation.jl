# # Solving a decomposition by column generation
#
# This tutorial takes a JuMP model, decomposes it with `@dantzig_wolfe`, and
# computes its bound by column generation. Every later tutorial starts from
# here and adds one feature.
#
# ## The problem
#
# The generalized assignment problem (GAP): machines ``k`` with capacities
# ``Q_k``, tasks ``t`` that take ``w_{kt}`` units of capacity and cost
# ``c_{kt}`` on machine ``k``. Each task goes to exactly one machine:
#
# ```math
# \begin{aligned}
# \min\ & \sum_{k, t} c_{kt}\, x_{kt} \\
# \text{s.t.}\ & \sum_k x_{kt} = 1 && \text{for each task } t \\
# & \sum_t w_{kt}\, x_{kt} \le Q_k && \text{for each machine } k \\
# & x_{kt} \in \{0, 1\}
# \end{aligned}
# ```
#
# The capacity constraint of a machine involves only that machine's
# variables: once the assignment constraints are set aside, the problem falls
# apart into one knapsack per machine. That is the structure Dantzig–Wolfe
# decomposition exploits.
#
# The instance has two machines and seven tasks, in the OR-Library text
# format: the numbers of machines and tasks, the costs, the weights, the
# capacities.
#
# !!! details "small_gap.txt"
#     ```@example
#     using Markdown; Markdown.MD(Markdown.Code("text", read(joinpath(@__DIR__, "..", "data", "small_gap.txt"), String))) # hide
#     ```
#
# ## The model
#
# The model is an ordinary JuMP model, written once as a function of the
# documentation's own module `VertigoDoc` (not part of Vertigo), so that every
# tutorial builds the same one; its source is in the box below and on the
# [home page](../index.md#The-design).

using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "..", "VertigoDoc.jl")) #hide
data = VertigoDoc.small_gap()
model = VertigoDoc.gap_model(data)
nothing #hide

# !!! details "The model (`VertigoDoc.gap_model`)"
#     ```@example
#     using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "..", "models", "gap_model.jl"), String))) # hide
#     ```
#
# For reference, HiGHS solves it directly; the optimum is 63:

reference = VertigoDoc.gap_model(data)
optimize!(reference)
@assert objective_value(reference) ≈ 63 #hide
objective_value(reference)

# ## Decomposing the model
#
# `@dantzig_wolfe` takes the model and one line per variable or constraint
# name, saying where it goes. In a pattern, a named index (`k`) is captured
# and used in the assignment; `_` matches any index:

decomposition, subproblem_of = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
nothing #hide

# - `x[k, _] => subproblem(k)`: every variable `x[k, t]` belongs to the
#   subproblem of machine `k`
# - `knapsack[k] => subproblem(k)`: machine `k`'s capacity constraint too
# - `assign[_] => master()`: the assignment constraints stay in the master,
#   where they link the machines
#
# The result is the decomposition and a dictionary from each value of `k`
# to the identifier of its subproblem. There is one subproblem per machine:

subproblem_of

# The models of the master and of the subproblems use the optimizer of your
# JuMP model, here HiGHS, and keep its settings: `set_silent` made them all
# silent.
#
# ## Running column generation
#
# `run_col_gen` solves the master LP over all
# the columns, generating them as it goes. It prints one line per iteration:

result = run_col_gen(decomposition, ColGenConfig())
@assert result.status == optimal #hide
@assert result.incumbent_dual_bound ≈ 63 #hide
nothing #hide

# Read the log from the right: `mlp` is the value of the master LP over the
# columns found so far, `DB*` the best dual bound, and `cols` the columns
# added. Early on, `mlp` is huge because artificial variables, at a high
# cost, stand in for the missing columns. The run stops when the two values
# meet. The [Column generation](../algorithms/column_generation.md) page explains each phase and column.
#
# The result holds the status and the two values:

(result.status, result.master_lp_obj, result.incumbent_dual_bound)

# The status `optimal` means the master LP is solved over *all* columns,
# not only those generated: its value, 63, is a bound on the integer
# optimum. Here it equals the optimum, and an integer solution of that value
# was met along the way:

result.ip_incumbent.obj_value

# ## The same run, step by step
#
# `run_col_gen` builds a workspace from the decomposition and the
# configuration, and runs it, wrapped in a logger unless `silent = true`. The
# three steps can be written out, which is how you keep the workspace to
# inspect it afterwards. A decomposition serves one run, so it is built
# again here:

model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
workspace = ColGenWorkspace(decomposition, ColGenConfig(silent = true))
result = run_column_generation(workspace)
@assert result.incumbent_dual_bound ≈ 63 #hide
(result.status, result.incumbent_dual_bound)

# ## What you have, and what is next
#
# Column generation gave a bound of 63, and here the integer optimum too.
# That is luck: the master LP solution is usually fractional, and closing the
# gap takes a search tree, the subject of the
# [next tutorial](02_branch_and_price.md).
#
# Two limits to know now. The result gives the value of the integer solution,
# not which machine each task goes to: no public function maps it back to
# `x` yet. And a decomposition serves one run: build it again before solving
# it another way ([issue #181](https://github.com/nablarise/Vertigo.jl/issues/181)).
