# # Identical machines and opening costs
#
# When several blocks are copies of one another, pricing each copy solves
# the same problem again. Declaring them identical prices one representative
# and lets the master use it as many times as there are copies. A **setup
# variable** then adds a cost per copy used. This tutorial assumes the
# [first one](01_column_generation.md).
#
# ## The problem
#
# A plant rents machines of two types, five copies of each. The types are
# the first two machines of instance a10100: copies of a type have its costs,
# weights and capacity. Each of the 100 tasks goes to one copy:
#
# ```math
# \begin{aligned}
# \min\ & \sum_{m \in \{1,2\}} \sum_{i=1}^{5} \sum_t c_{mt}\, x_{mit} \\
# \text{s.t.}\ & \sum_{m, i} x_{mit} = 1 && \text{for each task } t \\
# & \sum_t w_{mt}\, x_{mit} \le Q_m && \text{for each copy } i \text{ of type } m \\
# & x_{mit} \in \{0, 1\}
# \end{aligned}
# ```

using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "..", "VertigoDoc.jl")) #hide
data = VertigoDoc.a10100()
types = 1:2
copies = 5
tasks = axes(data.cost, 2)
nothing #hide

# `VertigoDoc.a10100()` reads the instance file. The model is written for a set of machines `K` and a function giving the
# type of each machine, so that the same code serves both ways of declaring
# them:

function fleet_model(K, type_of)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[k in K, t in tasks], Bin)
    @constraint(model, assign[t in tasks], sum(x[k, t] for k in K) == 1)
    @constraint(model, knapsack[k in K],
        sum(data.weight[type_of[k], t] * x[k, t] for t in tasks) <=
        data.capacity[type_of[k]])
    @objective(model, Min,
        sum(data.cost[type_of[k], t] * x[k, t] for k in K, t in tasks))
    return model
end
nothing #hide

# ## Ten ordinary machines
#
# The naive way: ten machines, numbered 1 to 10, the first five of type 1.

K = 1:10
type_of = Dict(k => (k <= copies ? 1 : 2) for k in K)
model = fleet_model(K, type_of)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
ten = run_col_gen(decomposition, ColGenConfig(silent = true))
@assert isapprox(ten.incumbent_dual_bound, 2202; atol = 1e-4) #hide
(length(subproblem_ids(decomposition)), ten.incumbent_dual_bound)

# Ten subproblems, and every iteration prices all of them, although only two
# distinct problems exist.
#
# ## Two identical blocks
#
# `identical(name, um)`
# returns one index that stands for up to `um` copies. Used as the index set
# of the machines, it makes `x[k, t]` the variable of one representative
# copy, and the subproblem it annotates gets the multiplicities ``L = 0`` and
# ``U = 5``: the master may use between 0 and 5 of its columns at once.

K = [identical(Symbol(:type, m), copies) for m in types]

# A block prints as its name and multiplicities. The model and the
# annotations are unchanged:

type_of = Dict(k => m for (m, k) in enumerate(K))
model = fleet_model(K, type_of)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
two = run_col_gen(decomposition, ColGenConfig(silent = true))
@assert isapprox(two.incumbent_dual_bound, 2202; atol = 1e-4) #hide
(length(subproblem_ids(decomposition)), two.incumbent_dual_bound)

# The same bound, 2202, with two subproblems instead of ten: each iteration
# solves two pricing problems instead of ten. The bound cannot differ: the
# master over the copies' columns is the same LP, written once per type.
#
# ## Opening costs: the setup variable
#
# Now each copy used costs 300 to rent. A binary ``y_k`` says that copy ``k``
# is rented; a task can only go to a rented copy:
#
# ```math
# \sum_t w_{kt}\, x_{kt} \le Q_k\, y_k, \qquad \text{cost } 300\, y_k
# ```
#
# Annotating `y[k] => setup(k)` makes ``y_k`` the **setup variable** of the
# subproblem: a column with ``y_k = 1`` counts as one copy in the convexity
# constraint, and the column of the empty solution, with ``y_k = 0``, counts
# for nothing. So the master pays the opening cost exactly once per copy it
# uses.

opening = 300.0

function rented_fleet_model(K, type_of)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, x[k in K, t in tasks], Bin)
    @variable(model, y[k in K], Bin)
    @constraint(model, assign[t in tasks], sum(x[k, t] for k in K) == 1)
    @constraint(model, knapsack[k in K],
        sum(data.weight[type_of[k], t] * x[k, t] for t in tasks) <=
        data.capacity[type_of[k]] * y[k])
    @objective(model, Min,
        sum(data.cost[type_of[k], t] * x[k, t] for k in K, t in tasks) +
        sum(opening * y[k] for k in K))
    return model
end

model = rented_fleet_model(K, type_of)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    y[k] => setup(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
rented = run_col_gen(decomposition, ColGenConfig(silent = true))
@assert isapprox(rented.incumbent_dual_bound, 4269.25; atol = 1e-3) #hide
rented.incumbent_dual_bound

# The bound rises from 2202 to 4269.25: the master now balances the tasks'
# costs against renting fewer copies. A setup variable must be binary (or
# fixed to 1), and its value 0 must force an empty solution, as the capacity
# constraint does here; otherwise the master LP may be unbounded.
#
# !!! warning "Setup variables need identical blocks"
#     On an ordinary subproblem — machines indexed `1:10` — `setup(k)`
#     forces the setup variable to 1 in every column and gives a wrong
#     bound: on this fleet, 5202, which charges the ten copies whatever the
#     solution ([issue #180](https://github.com/nablarise/Vertigo.jl/issues/180)).
#     Until it is fixed, declare each machine as a block of one copy,
#     `[identical(Symbol(:machine, i), 1) for i in 1:10]`, which gives the
#     right bound, 4269.25.
#
# ## What you have, and what is next
#
# Declaring the copies identical cut the pricing problems per iteration from
# ten to two for the same bound, 2202; a setup variable then priced the
# rental of each copy, for a bound of 4269.25.
#
# Limits: branching is done on the representative's variables, and when the
# columns of identical copies mix, the search can end with status
# `BRANCHING_INCOMPLETE` (see [Branching](@ref)). With
# [`Vertigo.Optimizer`](@ref), `value` throws on the variables of a block of
# several copies, which have one value per copy. Writing an initial
# solution for identical copies takes one dictionary per copy (see
# [Starting from known solutions](07_external_solutions.md)).
#
# Next, [pure master variables](04_pure_master_variables.md): variables that
# belong to no machine.
