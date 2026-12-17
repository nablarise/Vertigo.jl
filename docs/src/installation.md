```@meta
CurrentModule = Vertigo
```

# Installation

Vertigo is not registered. Add it from its repository, with JuMP and a
solver for the master and the subproblems. The examples of this site use
HiGHS, which is open source:

```julia
using Pkg
Pkg.add(url = "https://github.com/nablarise/Vertigo.jl")
Pkg.add(["JuMP", "HiGHS"])
```

Vertigo needs a solver that returns dual values for the master LP and solves
the subproblems as integer programs. A commercial solver works the same way:
pass its optimizer to `Model`, as for any JuMP model.

Check the installation by solving the [Quickstart](@ref) model.
