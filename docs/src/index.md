```@meta
CurrentModule = Vertigo
```

# Vertigo.jl

Vertigo solves mixed-integer programs that fall apart into independent blocks
once a few linking constraints are set aside: assigning tasks to machines,
packing items into bins, routing vehicles. You write the model in JuMP as you
would for any solver, say which constraints link the blocks, and Vertigo
solves it by Dantzig–Wolfe decomposition: column generation for the bound,
branch-cut-and-price for the integer optimum.

The package is experimental.

## The problem it solves

A model with blocks ``k \in K``, each with its own variables ``x^k`` and
constraints ``x^k \in X^k``, tied together by linking constraints and,
possibly, by variables ``y`` that belong to no block:

```math
\begin{aligned}
\min\ & \sum_{k \in K} c^k x^k + d\, y \\
\text{s.t.}\ & \sum_{k \in K} A^k x^k + B y \;\gtreqless\; a \\
& x^k \in X^k, \quad k \in K \\
& l \le y \le u
\end{aligned}
```

Vertigo replaces each block by the solutions it can take. A solution
``x^k_q`` of block ``k`` becomes a column of the **master problem**, with a
variable ``\lambda_q`` saying how much of it is used:

```math
\begin{aligned}
\min\ & \sum_{k \in K} \sum_{q \in Q^k} (c^k x^k_q)\, \lambda_q + d\, y \\
\text{s.t.}\ & \sum_{k \in K} \sum_{q \in Q^k} (A^k x^k_q)\, \lambda_q + B y \;\gtreqless\; a
  && (\pi) \\
& L^k \le \sum_{q \in Q^k} \lambda_q \le U^k, \quad k \in K && (\nu^k) \\
& \lambda \ge 0, \quad l \le y \le u
\end{aligned}
```

The second family of rows, the **convexity constraints**, says how many
copies of block ``k`` a solution uses: one by default (``L^k = 0``,
``U^k = 1``), between ``L^k`` and ``U^k`` when the block stands for
identical copies.

The master has one column per solution of every block, far too many to
write. Column generation keeps a few of them and asks each block, given the
dual values ``\pi`` and ``\nu^k`` of the master, for a solution whose
**reduced cost**

```math
\bar c^k(x) = (c^k - \pi^\top A^k)\, x - \nu^k
```

is negative, that is, a column that would improve the master. Each block
answers by solving its **pricing problem**, ``\min_{x \in X^k} \bar c^k(x)``.
Its optimal value also gives a **dual bound**, a value no solution can beat:

```math
z_{DB}(\pi) = \pi^\top a
  + \sum_{k \in K} m^k \min_{x \in X^k} (c^k - \pi^\top A^k)\, x
  + \text{(the best value of the } y \text{ terms within their bounds)}
```

where ``m^k`` is ``U^k`` when the minimum is negative and ``L^k`` otherwise.

**Notation used on every page.** Where:

- ``x^k``, ``X^k``: the variables and the constraints of block ``k``, its
  *subproblem* (the variables you annotate with `subproblem(k)`)
- ``c^k``, ``A^k``: their costs and their coefficients in the linking
  constraints
- ``y``, ``d``, ``B``: the *pure master variables*, which belong to no block
  (annotated with `master()`)
- ``a``: the right-hand sides of the linking constraints, the *master
  constraints*
- ``\lambda_q``: the master variable of column ``q``
- ``L^k``, ``U^k``: the lower and upper multiplicities of block ``k``, set
  with `identical`
- ``\pi``, ``\nu^k``: the dual values of the master constraints and of the
  convexity constraints
- ``z_{MLP}``: the value of the master LP over the columns generated so far
- ``z_{DB}``: the best dual bound found
- ``z_{IP}``: the value of the best integer solution found, the *incumbent*

## The design

You describe the decomposition by annotating the names of your JuMP model:
which variables and constraints go to which block, which stay in the master.
The model below assigns seven tasks to two machines. Each machine's capacity
constraint involves only that machine's variables, so each machine is a
block; the constraints that assign every task to one machine link them.

The documentation builds its models and datasets with the functions of a
small module, `VertigoDoc`, which lives in the documentation, not in the
package. This one is a JuMP model like any other: a binary ``x_{kt}`` per
machine ``k`` and task ``t``, an assignment constraint per task, a capacity
constraint per machine, and the total assignment cost to minimise.

```@example
using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "models", "gap_model.jl"), String))) # hide
```

`@dantzig_wolfe` then says where each name goes: the variables and the
capacity constraint of machine `k` to subproblem `k`, the assignment
constraints to the master.

```@example home
using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "VertigoDoc.jl")) # hide
data = VertigoDoc.small_gap()
model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
nothing # hide
```

The same constraint matrix, before and after: the decomposition only
reorders it, so that each machine's rows and columns form a block and the
assignment rows sit on top, linking them. Hover a cell to see its row and
column.

```@example home
include(joinpath(@__DIR__, "views.jl")) # hide
let # hide
    machines, tasks = axes(data.cost) # hide
    cols = [Dict("name" => "x[$k,$t]", "block" => string(k)) for t in tasks for k in machines] # hide
    col_of = Dict(model[:x][k, t] => (t - 1) * length(machines) + (k - 1) for k in machines, t in tasks) # hide
    rows = [[Dict("name" => "assign[$t]", "block" => "master") for t in tasks]; [Dict("name" => "knapsack[$k]", "block" => string(k)) for k in machines]] # hide
    entries = [[t - 1, col_of[model[:x][k, t]]] for t in tasks for k in machines] # hide
    append!(entries, [[length(tasks) + k - 1, col_of[model[:x][k, t]]] for k in machines for t in tasks]) # hide
    blocks = [Dict("id" => "master", "label" => "master"); [Dict("id" => string(k), "label" => "subproblem $k") for k in machines]] # hide
    view("matrix", Dict("rows" => rows, "cols" => cols, "entries" => entries, "blocks" => blocks); root = ".", height = 330) # hide
end # hide
```

Then you choose how far to go. `run_col_gen` solves the master LP
and returns its bound; `run_branch_and_price` searches a tree whose
every node runs column generation, until it proves an integer optimum. Every
setting of both lives in two configuration objects, described on the
[Options](@ref) page.

## Where the time goes

Column generation alternates between the master LP and the pricing problems.
The master LP is small, since it holds only the generated columns. The
pricing problems are where the time goes: one integer program per block at
every iteration, and an iteration count that grows with the instance. In the
search tree, every node repeats this.

Vertigo works on each of these costs:

| Cost | What reduces it | Where |
|:---|:---|:---|
| one pricing problem per block | identical blocks priced once | [Identical machines and opening costs](generated/03_identical_machines.md) |
| a MIP solver for each pricing problem | your own algorithm in its place | [Pricing with your own algorithm](generated/05_custom_pricer.md) |
| many iterations, oscillating duals | smoothing the duals | [Dual smoothing](@ref) |
| many master LP solves | a subgradient warm start | [Subgradient warm start](@ref) |
| a weak bound, a large tree | cuts on the original variables | [Cut separation](@ref) |
| nodes explored before an incumbent | heuristics and known solutions | [Primal heuristics](@ref) |

## Interchangeable components

| Component | Choices | Set with |
|:---|:---|:---|
| how a block is priced | its JuMP model and the solver; a knapsack algorithm (`KnapsackPricer`); your function | `set_pricer!` |
| dual stabilization | none; smoothing | `smoothing_alpha` in [`ColGenConfig`](@ref) |
| dual warm start | none; subgradient | `subgradient_iterations` in [`ColGenConfig`](@ref) |
| cuts | none; your separator | `separator` in [`BranchCutPriceConfig`](@ref) |
| node selection | depth first, breadth first, best bound first, beam, limited discrepancy | `strategy` in [`BranchCutPriceConfig`](@ref) |
| branching | most fractional variable; strong branching | `branching_strategy` in [`BranchCutPriceConfig`](@ref) |
| primal heuristics | restricted master IP; your function; a known solution | `rmp_heuristic`, `primal_heuristic`, `initial_solution` in [`BranchCutPriceConfig`](@ref) |

## Where to go next

- [Quickstart](@ref): solve the model above in a page.
- [Column generation](@ref): how the bound is computed, and the settings of
  each step.
- [Solving a decomposition by column generation](generated/01_column_generation.md):
  the first tutorial, from a JuMP model to a bound.
- [Concepts](@ref): how the package is built, for contributors.
