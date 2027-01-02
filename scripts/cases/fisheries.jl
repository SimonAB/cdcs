# With CausalDynamics, CausalWorkbench and DAGMakie installed, run julia fisheries.jl
# to check both graphs. For interactive use, include("fisheries.jl") in Julia, then
# run handle = explore(false) and close(handle) when finished.
using DAGMakie, CausalDynamics, CausalWorkbench

function intervention_graph(direct)
    variables = direct ? (:x, :y, :residual) : (:x, :y, :driver)
    nodes = [TemporalNodeSpec(name; value_representation=:state) for name in variables]
    edges = direct ? [(:x, :y, 1), (:residual, :y, 1)] : [(:driver, :x, 0), (:driver, :y, 1)]
    push!(edges, (:y, :y, 1))
    return TemporalDAGSpec(; entity=:system, nodes, edges)
end


function fisheries(direct; preview=false, measured=false)
    spec = intervention_graph(direct)
    state = CausalWorkbench.from_temporal_spec(spec)
    hidden = measured ? Symbol[] : [direct ? :residual : :driver]
    targets = preview ? [:x] : Symbol[]
    ids(names) = [DAGMakie.NodeID(string(name)) for name in names]
    query = DAGMakie.DAGQuery(; exposure=ids([:x]), outcome=ids([:y]),
        latent=ids(hidden), intervention_preview=ids(targets))
    DAGMakie.apply_command!(state, DAGMakie.SetQuery(query))
    diagnosis = CausalWorkbench.diagnose_longitudinal_query(
        CausalDynamics.unroll_temporal_dag(spec, 3), :x, 1, :y, 2;
        latent=hidden, intervention_preview=targets)
    return (; state, diagnosis)
end

function explore(direct; port=8091, kwargs...)
    example = fisheries(direct; kwargs...)
    @show example.diagnosis
    return DAGMakie.dag_studio(example.state; horizon=3, port)
end

if abspath(PROGRAM_FILE) == @__FILE__
    for direct in (true, false), measured in (false, true), preview in (false, true)
        (; state, diagnosis) = fisheries(direct; measured, preview)
        @assert length(state.query.intervention_preview) == Int(preview)
        @assert isnothing(CausalWorkbench.workbench_temporal_payload(state, 3).error)
        println((; direct, measured, preview, diagnosis.point_identifiable,
            diagnosis.point_adjustment, diagnosis.estimand_status))
    end
end
