```@meta
CurrentModule = Vertigo
```

# Recipes

One section per extension point: when you need it, the steps, and a
runnable example of its effect. The roles these recipes rely on are on
[Concepts](@ref).

```@setup recipes
using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "..", "VertigoDoc.jl"))
```

## Build a decomposition by hand

**When:** your model does not come from JuMP, or you generate the master
and the subproblems yourself, or you are testing a part of the algorithm on
a decomposition you control. Users of `@dantzig_wolfe` never need this.

The builder takes the decomposition in the terms of the
[home page](@ref "The problem it solves"): subproblems with their
multiplicities, their variables with original costs ``c^k``, their
coefficients ``A^k`` in the master constraints, the right-hand sides ``a``,
and a key for each original variable. You supply the solver models.

**1. The master model**: the master constraints with an empty left-hand
side (the columns fill it) and their right-hand side, plus the two
convexity rows of each subproblem.

```@example recipes
data = VertigoDoc.small_gap()
machines, tasks = axes(data.cost)

master = Model(HiGHS.Optimizer)
set_silent(master)
@constraint(master, assign[t in tasks], 0 == 1)      # Σ columns = 1
@constraint(master, lower[k in machines], 0 >= 0)   # Σ λ ≥ L^k = 0
@constraint(master, upper[k in machines], 0 <= 1)   # Σ λ ≤ U^k = 1
@objective(master, Min, 0)
nothing # hide
```

**2. The subproblem models**, each with its own constraints ``X^k``. The
objective is left empty: column generation writes the reduced costs into it.

```@example recipes
subproblem_models = Dict{PricingSubproblemId,Any}()
z = Dict{Int,Any}()
for k in machines
    sp = Model(HiGHS.Optimizer)
    set_silent(sp)
    z[k] = @variable(sp, [t in tasks], Bin)
    @constraint(sp, sum(data.weight[k, t] * z[k][t] for t in tasks) <= data.capacity[k])
    subproblem_models[PricingSubproblemId(k)] = backend(sp)
end
```

**3. The builder**, keyed here by `(machine, task)`. Each subproblem gets its
fixed cost and multiplicities; each variable its cost, its coefficient in
the master constraints, and its key; each master constraint its right-hand
side.

```@example recipes
builder = DWReformulationBuilder{Tuple{Int,Int}}(minimize = true)
for k in machines
    add_subproblem!(builder, PricingSubproblemId(k), 0.0, 0.0, 1.0)  # fixed cost, L, U
end
for k in machines, t in tasks
    variable = index(z[k][t])
    add_sp_variable!(builder, PricingSubproblemId(k), variable, Float64(data.cost[k, t]))
    add_coupling_coefficient!(builder, PricingSubproblemId(k), variable, index(assign[t]), 1.0)
    add_mapping!(builder, (k, t), PricingSubproblemId(k), variable)
end
for t in tasks
    add_coupling_constraint!(builder, index(assign[t]), 1.0)
end
decomposition = build(builder)
nothing # hide
```

**4. Attach the models**, telling which rows are the convexity constraints
of each subproblem:

```@example recipes
set_models!(decomposition, backend(master), subproblem_models,
    Dict(PricingSubproblemId(k) => TaggedCI(index(upper[k])) for k in machines),
    Dict(PricingSubproblemId(k) => TaggedCI(index(lower[k])) for k in machines))
by_hand = run_col_gen(decomposition, ColGenConfig(silent = true))
@assert by_hand.incumbent_dual_bound ≈ 63 # hide
by_hand.incumbent_dual_bound
```

To get an integer solution, give the decomposition to
[`Vertigo.Optimizer`](@ref) instead of `run_col_gen`, and read the value of a
variable with its key: `MOI.get(optimizer, MOI.VariablePrimal(), (k, t))`.

The same model through `@dantzig_wolfe` gives the same bound:

```@example recipes
model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
annotated = run_col_gen(decomposition, ColGenConfig(silent = true))
@assert annotated.incumbent_dual_bound ≈ by_hand.incumbent_dual_bound # hide
annotated.incumbent_dual_bound
```

!!! details "The model (`VertigoDoc.gap_model`)"
    ```@example
    using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "..", "models", "gap_model.jl"), String))) # hide
    ```

The builder has three more calls: `add_setup_variable!` declares a setup
variable with its two convexity rows; `add_pure_master_variable!`,
`add_pure_master_coupling!` and `add_pure_master_mapping!` declare a pure
master variable ``y`` with its cost, bounds, integrality and coefficients.

## A separator as a type

**When:** your separator carries state worth naming — a precomputed
structure, statistics, settings — or several separators share code. For a
one-off, `CustomCutSeparator` with a function is enough (see
[Cut separation](@ref)).

**Steps:** subtype `AbstractCutSeparator`, and add a method to
`Vertigo.separate` that takes the separator and the dictionary of the master
solution, and returns a vector of `SeparatedCut`s. Why the method: the
branch-and-price only ever calls `separate(separator, values)`.

The example separates the capacity cuts of the
[cut separation](@ref "Example: machines that must hold every task")
example, and counts its calls:

```@example recipes
include(joinpath(@__DIR__, "..", "VertigoDoc.jl"))
opening_data = VertigoDoc.opening_costs_data()

mutable struct CapacitySeparator <: AbstractCutSeparator
    y::Any                    # the opening variables of the model
    lp::Model                 # the separation LP, built once
    ψ::Vector{VariableRef}
    calls::Int
end

function CapacitySeparator(y, data)
    machines = eachindex(data.capacity)
    H = [h for h in Iterators.product(fill(0:1, length(machines))...)
         if sum(h .* data.capacity) >= sum(data.weight)]
    lp = Model(HiGHS.Optimizer)
    set_silent(lp)
    @variable(lp, ψ[machines] >= 0)
    @constraint(lp, [h in H], sum(ψ[k] * h[k] for k in machines) >= 1)
    return CapacitySeparator(y, lp, ψ, 0)
end

function Vertigo.separate(s::CapacitySeparator, values)
    s.calls += 1
    machines = eachindex(s.ψ)
    ȳ = [get(values, s.y[k], 0.0) for k in machines]
    @objective(s.lp, Min, sum(ȳ[k] * s.ψ[k] for k in machines))
    optimize!(s.lp)
    if objective_value(s.lp) >= 1 - 1e-6
        return SeparatedCut{VariableRef}[]
    end
    cut = Dict(s.y[k] => value(s.ψ[k]) for k in machines)
    return [SeparatedCut{VariableRef}(cut, MOI.GreaterThan(1.0))]
end

model = VertigoDoc.opening_costs_model(opening_data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    y[k] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
separator = CapacitySeparator(model[:y], opening_data)
config = BranchCutPriceConfig(separator = separator, max_cut_rounds = 20,
    min_gap_improvement = 0.0, node_limit = 1, rmp_heuristic = false)
result = run_branch_and_price(BranchCutPriceWorkspace(decomposition, config))
@assert isapprox(result.root_lp_value, 440.395; atol = 1e-3) # hide
(result.root_lp_value, separator.calls)
```

!!! details "The model (`VertigoDoc.opening_costs_model`)"
    ```@example
    using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "..", "models", "opening_costs.jl"), String))) # hide
    ```

The root bound is the one the function separator gives, about 440.4; the
call count is indicative.

## A search strategy

**When:** the built-in node orders (depth first, breadth first, best bound,
beam, limited discrepancy) do not fit, for instance to explore a preferred
child first. The search strategy contract is not exported: write the names
with their module, and expect them to move.

**Steps:** a strategy is a type and four methods. `init_container` returns
the container of open nodes with the root in it; `select_node!` removes and
returns the next node; `insert_node!` adds a node; `is_empty_container`
tells when the container is empty. Optionally, `insert_children!` inserts
the two children of a branched node at once (by default, one after the
other). Why a container of your own type: the search loop dispatches
`is_empty_container` on the container alone.

The example explores the *last* child of each node first, the opposite of
the default depth-first order:

```@example recipes
const TS = Vertigo.TreeSearch

struct LastChildFirst <: TS.AbstractSearchStrategy end

struct NodeStack{N}
    nodes::Vector{N}
end

TS.init_container(::LastChildFirst, root, _minimize) = NodeStack([root])
TS.select_node!(::LastChildFirst, stack::NodeStack) = pop!(stack.nodes)
TS.insert_node!(::LastChildFirst, stack::NodeStack, node) = push!(stack.nodes, node)
TS.is_empty_container(stack::NodeStack) = isempty(stack.nodes)

data = VertigoDoc.a10100()
model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
config = BranchCutPriceConfig(strategy = LastChildFirst(), rmp_heuristic = false)
result = run_branch_and_price(BranchCutPriceWorkspace(decomposition, config))
@assert result.status == Vertigo.OPTIMAL # hide
@assert result.incumbent.obj_value ≈ 1360 # hide
(result.status, result.incumbent.obj_value, result.nodes_explored)
```

The optimum is the one of the default strategy, 1360; the node count is
indicative.
