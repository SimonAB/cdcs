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
    noise_fill = "#fff0dc", noise_line = "#97734b",
)

const DARK = (
    background = "#111827", ink = "#eef2f8", muted = "#cbd5e1",
    edge = "#94a3b8", action = "#73c9ca", action_ink = "#10252e",
    observed_fill = "#1e293b", observed_line = "#8fa0b7",
    latent_fill = "#183035", latent_line = "#73c9ca",
    noise_fill = "#362b24", noise_line = "#cead85",
)

function render_cdm_card(path, teaser, post_intervention, colours)
    positions = Point2f[
        (320, 510), (570, 502), (320, 300), (790, 300), (790, 116),
        (320, 116), (1020, 300), (1020, 116), (535, 116),
    ]
    node_sizes = [132, 215, 146, 132, 132, 146, 112, 112, 132]
    labels = [teaser.nlabels; "Yₜ₋₁"; "Uˣₜ"; "Uʸₜ"; "Uʸₜ₋₁"]
    labels[teaser.treatment] *= " = a"

    fills = fill(colours.observed_fill, nv(post_intervention))
    fills[teaser.latent_nodes] .= colours.latent_fill
    fills[teaser.treatment] = colours.action
    noise_nodes = 7:9
    fills[noise_nodes] .= colours.noise_fill
    outlines = fill(colours.observed_line, nv(post_intervention))
    outlines[noise_nodes] .= colours.noise_line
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
        node_attr = (; strokecolor = outlines), node_strokewidth = strokes,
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
# Restore the previous assay and the process and assay inputs from the
# worked host-immunity example in Chapter 28.
graph = copy(teaser.graph)
add_vertices!(graph, 4)
add_edge!(graph, 3, 6)  # Xₜ₋₁ → Yₜ₋₁
add_edge!(graph, 7, 4)  # Uˣₜ → Xₜ
add_edge!(graph, 8, 5)  # Uʸₜ → Yₜ
add_edge!(graph, 9, 6)  # Uʸₜ₋₁ → Yₜ₋₁
post_intervention = DAGMakie.do_surgery(graph, teaser.treatment)
@assert isempty(inneighbors(post_intervention, teaser.treatment))
@assert Set((src(edge), dst(edge)) for edge in edges(post_intervention)) ==
    Set([(1, 4), (2, 4), (3, 4), (3, 6), (4, 5), (7, 4), (8, 5), (9, 6)])
@assert !is_cyclic(post_intervention)
out = only(ARGS)
render_cdm_card(joinpath(out, "cdm-preview.png"), teaser, post_intervention, LIGHT)
render_cdm_card(joinpath(out, "cdm-preview-dark.png"), teaser, post_intervention, DARK)
println("Rendered the verified nine-node CDM intervention graph in both themes.")
