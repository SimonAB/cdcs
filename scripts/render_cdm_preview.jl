# Run from the CDCS book checkout:
# julia --project=. --threads=auto /path/to/cdcs/scripts/render_cdm_preview.jl /path/to/cdcs/assets
include(joinpath(pwd(), "scripts", "ensure_packages.jl"))
include(joinpath(pwd(), "scripts", "biological_showcases.jl"))
@auto_using CairoMakie DAGMakie Graphs

const LIGHT = (
    background = "#f8f8f3", ink = "#122938", muted = "#304653",
    edge = "#516471", action = "#167881", action_ink = "#ffffff",
    observed_fill = "#ffffff", observed_line = "#708895",
    latent_fill = "#e9f3f1", latent_line = "#357980",
)

const DARK = (
    background = "#111827", ink = "#eef2f8", muted = "#cbd5e1",
    edge = "#94a3b8", action = "#73c9ca", action_ink = "#10252e",
    observed_fill = "#1e293b", observed_line = "#8fa0b7",
    latent_fill = "#183035", latent_line = "#73c9ca",
)

function render_cdm_card(path, teaser, post_intervention, colours)
    positions = Point2f[(355, 510), (717, 500), (355, 300), (900, 300), (900, 116)]
    node_sizes = [132, 215, 146, 132, 132]
    labels = copy(teaser.nlabels)
    labels[teaser.treatment] *= " = a"

    fills = fill(colours.observed_fill, nv(post_intervention))
    fills[teaser.latent_nodes] .= colours.latent_fill
    fills[teaser.treatment] = colours.action
    strokes = fill(2.5, nv(post_intervention))
    strokes[teaser.latent_nodes] .= 0
    strokes[teaser.treatment] = 0
    label_colours = fill(colours.ink, nv(post_intervention))
    label_colours[teaser.treatment] = colours.action_ink

    figure = Figure(size = (1200, 630), figure_padding = 0,
        backgroundcolor = colours.background)
    axis = Axis(figure[1, 1]; aspect = DataAspect(), backgroundcolor = colours.background)
    dagplot!(axis, post_intervention;
        layout = positions, labels, label_position = :inner,
        node_color = fills, node_size = node_sizes, node_marker = :circle,
        node_attr = (; strokecolor = colours.observed_line), node_strokewidth = strokes,
        nlabels_color = label_colours, nlabels_fontsize = 35,
        edge_color = [src(edge) == teaser.treatment ? colours.action : colours.edge
            for edge in edges(post_intervention)],
        edge_width = 3.4, arrow_size = 21,
    )
    limits!(axis, 0, 1200, 0, 630)
    hidedecorations!(axis)
    hidespines!(axis)

    # GraphMakie trims edges to the node markers. Draw dashed latent outlines
    # at that same boundary, using the one-unit-per-pixel axis.
    θ = range(0, 2π; length = 161)
    for i in teaser.latent_nodes
        x, y = positions[i]
        radius = 0.3525 * node_sizes[i]  # Makie’s normalised :circle radius
        lines!(axis, x .+ radius .* cos.(θ), y .+ radius .* sin.(θ);
            color = colours.latent_line, linestyle = :dash, linewidth = 2.8)
    end
    for (label, y) in [("Structure", 505), ("Latent state", 300), ("Observation", 116)]
        text!(axis, 70, y; text = label, align = (:left, :center),
            fontsize = 28, color = colours.muted)
    end
    save(path, figure; px_per_unit = 1)
    return path
end

CairoMakie.activate!()
teaser = host_immunity_teaser_dag()
post_intervention = DAGMakie.do_surgery(teaser.graph, teaser.treatment)
@assert isempty(inneighbors(post_intervention, teaser.treatment))
@assert Set((src(edge), dst(edge)) for edge in edges(post_intervention)) ==
    Set([(1, 4), (2, 4), (3, 4), (4, 5)])
@assert !is_cyclic(post_intervention)
out = only(ARGS)
render_cdm_card(joinpath(out, "cdm-preview.png"), teaser, post_intervention, LIGHT)
render_cdm_card(joinpath(out, "cdm-preview-dark.png"), teaser, post_intervention, DARK)
println("Rendered the verified five-node CDM intervention graph in both themes.")
