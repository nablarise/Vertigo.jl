using Documenter, Literate, Vertigo, ZipFile

const SRC = joinpath(@__DIR__, "src")

# The tutorials read GAP instance a10100 from the archive of the test suite.
function extract_instance(archive, entry, destination)
    reader = ZipFile.Reader(archive)
    file = only(f for f in reader.files if f.name == entry)
    write(destination, read(file))
    close(reader)
    return destination
end
extract_instance(joinpath(@__DIR__, "..", "test", "data", "gap", "gap_a.zip"), "a10100",
    joinpath(SRC, "data", "a10100"))

const TUTORIALS_IN = joinpath(SRC, "tutorials")
const TUTORIALS_OUT = joinpath(SRC, "generated")
for file in filter(endswith(".jl"), readdir(TUTORIALS_IN))
    Literate.markdown(joinpath(TUTORIALS_IN, file), TUTORIALS_OUT)
end

# The docstrings' doctests call Vertigo's names unqualified.
DocMeta.setdocmeta!(Vertigo, :DocTestSetup, :(using Vertigo); recursive = true)

makedocs(;
    modules = [Vertigo],
    sitename = "Vertigo.jl",
    format = Documenter.HTML(; prettyurls = true, repolink = "https://github.com/nablarise/Vertigo.jl"),
    remotes = nothing,
    checkdocs = :none,
    pages = [
        "Home" => "index.md",
        "Installation" => "installation.md",
        "Quickstart" => "quickstart.md",
        "Tutorials" => [
            "generated/01_column_generation.md",
            "generated/02_branch_and_price.md",
            "generated/03_identical_machines.md",
            "generated/04_pure_master_variables.md",
            "generated/05_custom_pricer.md",
            "generated/06_cuts.md",
            "generated/07_external_solutions.md",
            "generated/08_welcome_tour.md",
        ],
        "Options" => "options.md",
        "Algorithms" => [
            "algorithms/column_generation.md",
            "algorithms/smoothing.md",
            "algorithms/subgradient.md",
            "algorithms/branch_cut_price.md",
            "algorithms/cut_separation.md",
            "algorithms/branching.md",
            "algorithms/primal_heuristics.md",
        ],
        "Developer manual" => [
            "developers/concepts.md",
            "developers/recipes.md",
        ],
    ],
)

# GitHub Actions deploys only if `repo` is the repository it runs in, and the
# repository lives under `guimarqu`: `nablarise/Vertigo.jl` is a redirect.
deploydocs(;
    repo = "github.com/guimarqu/Vertigo.jl",
    devbranch = "main",
)
