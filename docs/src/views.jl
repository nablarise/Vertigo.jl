# Helpers that embed the views of docs/src/assets/views in a page. The data
# travels base64url-encoded in the query string, so a view needs no fetch.
using Base64, JSON

function view(kind, data; root, height = 420)
    encoded = replace(base64encode(JSON.json(data)), '+' => '-', '/' => '_', '=' => "")
    src = "$(root)/assets/views/$(kind).html?data=$(encoded)"
    return HTML("<iframe class=\"vertigo-view\" src=\"$(src)\" " *
        "style=\"width:100%;height:$(height)px;border:0\"></iframe>")
end

# A Graphviz file written by the `dot_file` setting, as the nodes and edges of
# the tree view. The status is the last line of a node label.
function dot_tree(path)
    nodes = Dict{String,Any}[]
    edges = Dict{String,Any}[]
    for line in eachline(path)
        node = match(r"^\s*n(\d+) \[label=\"(.*?)\", shape", line)
        edge = match(r"^\s*n(\d+) -> n(\d+) \[label=\"(.*?)\"\]", line)
        if !isnothing(node)
            lines = split(node[2], "\\n")
            push!(nodes, Dict("id" => node[1], "label" => join(lines, "\n"),
                "status" => String(last(lines))))
        elseif !isnothing(edge)
            push!(edges, Dict("source" => edge[1], "target" => edge[2],
                "label" => edge[3]))
        end
    end
    return Dict("nodes" => nodes, "edges" => edges)
end

# A flowchart: nodes as (id, label, x, y; href, kind, tip), edges as
# (source, target, label; back, bend). Positions run top to bottom.
node(id, label, x, y; href = "", kind = "step", tip = "", width = 200) =
    Dict("id" => id, "label" => label, "x" => x, "y" => y, "href" => href,
        "kind" => kind, "tip" => tip, "width" => width)
edge(source, target, label = ""; back = false, bend = 120) =
    Dict("source" => source, "target" => target, "label" => label,
        "back" => back, "bend" => bend)
flowchart(nodes, edges; root = "../..", height = 460) =
    view("flowchart", Dict("nodes" => nodes, "edges" => edges); root, height)
