```@meta
CurrentModule = Vertigo
```

# Branch-cut-and-price

Column generation gives the bound of the master LP; its solution is usually
fractional. Branch-cut-and-price turns that bound into a proven integer
optimum: it splits the problem into nodes, runs column generation (and cut
rounds) at each, and closes a node when its bound cannot beat the best
integer solution found. It is what `run_branch_and_price` runs.

With the notation of the [home page](@ref "The problem it solves"): each
node has its own ``z_{DB}``, the search keeps the incumbent ``z_{IP}``, and
it is over when every open node's bound reaches ``z_{IP}``.

```@setup bcp
using JuMP, HiGHS, Vertigo
include(joinpath(@__DIR__, "..", "VertigoDoc.jl"))
include(joinpath(@__DIR__, "..", "views.jl"))
```

## Overview

```@example bcp
flowchart([ # hide
    node("root", "Root node", 300, 30; kind = "start", href = "#Select-a-node"), # hide
    node("sel", "Select a node", 300, 110; href = "#Select-a-node"), # hide
    node("ev", "Evaluate: columns and cuts", 300, 190; href = "#Evaluate-the-node"), # hide
    node("pr", "Close the node?", 300, 280; kind = "decision", width = 150, href = "#Close-or-keep-the-node"), # hide
    node("he", "Primal heuristics", 300, 370; href = "#Primal-heuristics-at-the-node"), # hide
    node("br", "Branch: two children", 300, 450; href = "#Branch"), # hide
    node("end", "Result and status", 640, 110; kind = "end", href = "#Result-and-status"), # hide
], [ # hide
    edge("root", "sel"), edge("sel", "ev"), edge("ev", "pr"), # hide
    edge("pr", "he", "no"), edge("he", "br"), # hide
    edge("pr", "sel", "yes"; back = true, bend = -200), # hide
    edge("br", "sel", "open nodes left"; back = true, bend = -420), # hide
    edge("sel", "end", "no open node, or a limit"), # hide
], height = 520) # hide
```

## Select a node

The search keeps the open nodes and picks the next one with a **search
strategy**, the `strategy` setting of [`BranchCutPriceConfig`](@ref).
Depth first, the default, dives towards integer solutions and keeps few
nodes open; best bound first raises the global bound fastest. The strategies
are not exported, so they are written with their module:

| Strategy | Picks |
|:---|:---|
| `Vertigo.TreeSearch.DepthFirstStrategy()` | the last child created (default) |
| `Vertigo.TreeSearch.BreadthFirstStrategy()` | the oldest open node |
| `Vertigo.TreeSearch.DualBoundBestFirstStrategy()` | the open node with the best bound |
| `Vertigo.TreeSearch.BeamSearchStrategy(inner, width)` | the best `width` children per level, by a best-first `inner` strategy |
| `Vertigo.TreeSearch.LimitedDiscrepancyStrategy(inner, max)` | nodes reached with at most `max` departures from the preferred child |

**Stops the search** when no node is open, or when `node_limit` nodes have
been evaluated, or at `time_limit`.

## Evaluate the node

A node is the master with the branching constraints of its ancestors. Its
evaluation runs [column generation](@ref "Column generation"), starting
from all the columns of the previous nodes, then, if a separator is set,
alternates cut rounds and column generation until the cuts stop helping:

```@example bcp
flowchart([ # hide
    node("cg", "Column generation", 300, 30; href = "#Evaluate-the-node"), # hide
    node("sep", "Separate cuts on the master solution", 300, 115; href = "#Evaluate-the-node"), # hide
    node("t", "Keep going?", 300, 205; kind = "decision", width = 140, href = "#Evaluate-the-node"), # hide
    node("out", "Node bound z_DB", 300, 290; kind = "end"), # hide
], [ # hide
    edge("cg", "sep"), edge("sep", "t"), edge("t", "out", "otherwise"), # hide
    edge("t", "cg", "cuts added & LP moved"; back = true, bend = -260), # hide
], height = 350) # hide
```

The loop goes on while all of these hold: a round added cuts, fewer than
`max_cut_rounds` rounds ran, column generation ended `optimal`, and the master
LP value moved by at least `min_gap_improvement` (relative). The cuts, their
validity and how to write a separator are on [Cut separation](@ref).

**Hands on**: the column generation result of the last round: its status,
bound and master solution. The node's bound is never weaker than its
parent's.

## Close or keep the node

A node is closed, and no child is created, when:

- its master is infeasible, or a subproblem is, or its column generation
  stopped because the bound reached the incumbent
- its bound reaches the incumbent: ``z_{DB} \ge z_{IP} - 10^{-6}`` in
  minimisation, the tolerance `tol`
- column generation met an integer solution that improves the incumbent and
  closes the gap of the node

A node whose column generation hit the time limit stays open, with its bound,
and the search stops.

## Primal heuristics at the node

A node that stays open is a chance to find integer solutions before
branching: your `primal_heuristic` function, if any, then the restricted
master heuristic, which solves the master with integer columns. See
[Primal heuristics](@ref).

## Branch

The node is split on an original variable whose value, recovered from the
columns, is fractional: one child gets ``x \le \lfloor \bar x \rfloor``, the
other ``x \ge \lceil \bar x \rceil``. The constraint is written on the
original variable, so the pricing problems are unchanged and new columns
stay compatible with it. The choice of the variable is on
[Branching](@ref).

## Result and status

A run returns a `BPOutput`: the status, the incumbent (its value is
`incumbent.obj_value`), the best dual bound, the number of nodes evaluated,
and the master LP value at the root after the cut rounds.

| Status | Meaning |
|:---|:---|
| `OPTIMAL` | the incumbent's value matches the best dual bound |
| `INFEASIBLE` | the tree is explored, and no integer solution exists |
| `NODE_LIMIT` | `node_limit` nodes evaluated first |
| `TIME_LIMIT` | `time_limit` reached first |
| `BRANCHING_INCOMPLETE` | nodes were left that could not be branched on (their columns are fractional although the original variables are integral) |

The status values are not exported: write `Vertigo.OPTIMAL`.

## Example: the search tree

The `dot_file` setting writes the tree in Graphviz format. Below, the tree
of GAP instance a10100 (10 machines, 100 tasks) without the restricted
master heuristic, drawn from the file this build wrote. The shapes and
colours are those of the file; hover a node to see the branching decisions
that lead to it. The number of nodes changes from one run to the next.

```@example bcp
data = VertigoDoc.a10100()
model = VertigoDoc.gap_model(data)
decomposition, _ = @dantzig_wolfe model begin
    x[k, _] => subproblem(k)
    assign[_] => master()
    knapsack[k] => subproblem(k)
end
tree_file = tempname() * ".dot"
config = BranchCutPriceConfig(rmp_heuristic = false, dot_file = tree_file)
result = run_branch_and_price(BranchCutPriceWorkspace(decomposition, config))
@assert result.status == Vertigo.OPTIMAL # hide
@assert result.incumbent.obj_value ≈ 1360 # hide
(result.status, result.incumbent.obj_value, result.best_dual_bound)
```

```@example bcp
view("tree", dot_tree(tree_file); root = "../..", height = 460) # hide
```

!!! details "The model (`VertigoDoc.gap_model`)"
    ```@example
    using Markdown; Markdown.MD(Markdown.Code("julia", read(joinpath(@__DIR__, "..", "models", "gap_model.jl"), String))) # hide
    ```

## The search log

`log_level = 1` prints one line per node: its number, depth, status, the
best dual bound, the incumbent, the gap, the cuts and the time.
`log_level = 2` adds the branching decisions. `cg_log_level` prints the
column generation log of every node, see
[the column generation log](column_generation.md#The-log).

## Settings

All in [`BranchCutPriceConfig`](@ref); see [Options](@ref).

| Setting | Step |
|:---|:---|
| `strategy`, `node_limit`, `time_limit` | [Select a node](@ref) |
| `colgen`, `separator`, `max_cut_rounds`, `min_gap_improvement` | [Evaluate the node](@ref) |
| `tol` | [Close or keep the node](@ref) |
| `primal_heuristic`, `rmp_heuristic`, `rmp_time_limit`, `initial_solution` | [Primal heuristics at the node](@ref) |
| `branching_strategy` | [Branch](@ref) |
| `log_level`, `cg_log_level`, `dot_file` | [The search log](@ref) and [the tree file](@ref "Example: the search tree") |

## Limits

- The incumbent gives its value, not the values of your variables: no public
  function maps it back to them yet.
- The node count, and the tree, change between runs of the same model: the
  order in which equal-looking columns and variables are met is not fixed.
- Build a new decomposition and a new workspace for each run: a second
  `run_branch_and_price` on the same workspace throws an `ArgumentError`. See
  also the warning at the end of
  [Column generation](column_generation.md#Limits).
