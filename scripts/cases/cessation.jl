# Run julia cessation.jl with CausalDynamics, CSV and DataFrames installed.
# Writes cessation.csv beside this script. The paired analysis uses an aggregate estimate
# and standard error. No participant records are needed.
using CausalDynamics, CSV, DataFrames, Random, Statistics

# Calibrated loosely to NHEFS complete-case moments (Hernán & Robins textbook extract):
# baseline weight ~71 kg, mean 11-year gain among continuing smokers ~2.5 kg,
# additional gain among quitters ~3.5 kg (near the IPW/g-formula estimates).
# These are assumed inputs: contrasts between the regimes below restate the drift
# difference and are not estimates. Every regime sets `quit` in every year, so the
# relapse hazard applies only to simulations without an intervention.
const NHEFS_WT0 = 71.0
const NHEFS_DRIFT_CONTINUE = 2.5 / 11.0   # kg per year if smoking continues
const NHEFS_DRIFT_QUIT = (2.5 + 3.5) / 11.0
const NHEFS_RELAPSE_RATE = 0.18           # annual probability of relapse if untreated
const NHEFS_SIGMA_W = 0.35

"""
    nhefs_temporal_spec() -> TemporalDAGSpec

Annual smoking-cessation and body-weight `TemporalDAGSpec` for the NHEFS CDM:

- `:quit(t)` assigned cessation / sustained abstinence indicator
- `:weight(t - 1) -> :weight(t)` autoregressive weight memory
- `:quit(t) -> :weight(t)` contemporaneous cessation effect on weight gain
"""
function nhefs_temporal_spec()
    nodes = [
        TemporalNodeSpec(:quit; value_representation = :event, causal_role = :assigned),
        TemporalNodeSpec(:weight; value_representation = :state, causal_role = :outcome),
    ]
    edges = [
        (:weight, :weight, 1),
        (:quit, :weight, 0),
    ]
    return TemporalDAGSpec(; entity = :person, nodes, edges)
end

"""
    nhefs_cdm() -> DiscreteTimeCDM

Construct an annual discrete-time CDM for smoking cessation and weight change.
Occasion `1` is baseline `t = 0`; occasions `2:(horizon + 1)` advance years
`t = 1:horizon`.
"""
function nhefs_cdm(effect = 3.5)
    initialise = _ -> (quit = 0.0, weight = NHEFS_WT0)

    sample_noise = (rng, _, _) -> (
        eps_weight = NHEFS_SIGMA_W * randn(rng),
        u_relapse = rand(rng),
    )

    step = (state, occasion, noise, intervention) -> begin
        q_int = intervention_value(intervention, :quit, occasion, state.quit)
        q = if q_int === nothing
            # Natural dynamics: abstainers relapse with fixed hazard.
            if state.quit >= 0.5 && noise.u_relapse < NHEFS_RELAPSE_RATE
                0.0
            else
                state.quit
            end
        else
            Float64(q_int)
        end
        drift = q >= 0.5 ? NHEFS_DRIFT_CONTINUE + effect / 11 : NHEFS_DRIFT_CONTINUE
        weight = state.weight + drift + noise.eps_weight
        (; quit = q, weight = weight)
    end

    return DiscreteTimeCDM(
        [:quit, :weight];
        initialise, sample_noise, step,
    )
end

"""
    nhefs_regimes(horizon=11)

Build cessation schedules over `t = 0:horizon` (length `horizon + 1`).
"""
function nhefs_regimes(horizon::Int = 11)
    steps = 1:horizon
    schedules = [
        ("continue_smoking", zeros(horizon)),
        ("sustained_quit", ones(horizon)),
        ("pulse_quit_relapse", [t == 1 ? 1.0 : 0.0 for t in steps]),
    ]
    return [
        (
            name = name,
            intervention = CausalDynamics.do_sequence(:quit => vcat(0.0, sched)),
        )
        for (name, sched) in schedules
    ]
end

"""
    nhefs_cdm_experiment(; n_draws=2_000, seed=2026, horizon=11)

Run paired shared-`U` Monte Carlo counterfactuals across cessation regimes.
"""
function nhefs_cdm_experiment(; n_draws::Int = 2_000, seed::Int = 2026, horizon::Int = 11)
    n_draws ≥ 2 || throw(ArgumentError("n_draws must be ≥ 2"))
    horizon ≥ 11 || throw(ArgumentError("horizon must be ≥ 11 for the NHEFS 11-year window"))

    cdm = nhefs_cdm()
    regimes = nhefs_regimes(horizon)
    n_steps = horizon + 1
    rng = Xoshiro(seed)

    storage = Dict(
        r.name => (weight = Matrix{Float64}(undef, n_draws, n_steps),)
        for r in regimes
    )

    for draw in 1:n_draws
        factual = CausalDynamics.simulate(cdm, n_steps; rng)
        for r in regimes
            cf = CausalDynamics.counterfactual(cdm, factual.noise; intervention = r.intervention)
            storage[r.name].weight[draw, :] .= cf.series[:weight]
        end
    end

    inv_sqrt_n = 1.0 / sqrt(n_draws)
    trajectories = NamedTuple[]
    for r in regimes
        W = storage[r.name].weight
        for step in 0:horizon
            col = @view(W[:, step + 1])
            push!(trajectories, (
                regime = r.name,
                year = step,
                mean_weight = Statistics.mean(col),
                se_weight = Statistics.std(col) * inv_sqrt_n,
            ))
        end
    end

    continue_w = storage["continue_smoking"].weight
    sustained_w = storage["sustained_quit"].weight
    pulse_w = storage["pulse_quit_relapse"].weight
    contrasts = [
        (
            contrast = "sustained_quit_vs_continue",
            year = horizon,
            delta_weight = Statistics.mean(@view(sustained_w[:, end]) .- @view(continue_w[:, end])),
            se = Statistics.std(@view(sustained_w[:, end]) .- @view(continue_w[:, end])) * inv_sqrt_n,
        ),
        (
            contrast = "pulse_vs_continue",
            year = horizon,
            delta_weight = Statistics.mean(@view(pulse_w[:, end]) .- @view(continue_w[:, end])),
            se = Statistics.std(@view(pulse_w[:, end]) .- @view(continue_w[:, end])) * inv_sqrt_n,
        ),
        (
            contrast = "sustained_vs_pulse",
            year = horizon,
            delta_weight = Statistics.mean(@view(sustained_w[:, end]) .- @view(pulse_w[:, end])),
            se = Statistics.std(@view(sustained_w[:, end]) .- @view(pulse_w[:, end])) * inv_sqrt_n,
        ),
    ]

    return (
        trajectories = DataFrame(trajectories),
        contrasts = DataFrame(contrasts),
        storage = storage,
    )
end

function run_nhefs_cdm_counterfactuals(out_dir::AbstractString; kwargs...)
    mkpath(out_dir)
    result = nhefs_cdm_experiment(; kwargs...)
    CSV.write(joinpath(out_dir, "policy_means.csv"), result.trajectories)
    CSV.write(joinpath(out_dir, "policy_contrasts.csv"), result.contrasts)
    println(result.trajectories[result.trajectories.year .∈ Ref((0, 11)), :])
    println(result.contrasts)
    return result
end

using Test

function paired()
    dir = @__DIR__
    # NHEFS five-fold one-step estimate and standard error, in kg.
    estimate, se = 3.4165239266103393, 0.5283034507565265
    rng = Xoshiro(2027)
    regimes = nhefs_regimes()
    effects = estimate .+ se .* randn(rng, 10_000)
    weights = zeros(length(effects), 12, 3)
    for (i, effect) in enumerate(effects)
        model = nhefs_cdm(effect)
        noise = CausalDynamics.simulate(model, 12; rng).noise
        for (j, regime) in enumerate(regimes)
            path = CausalDynamics.counterfactual(model, noise; intervention = regime.intervention)
            weights[i, :, j] .= path.series[:weight]
        end
    end
    rows = NamedTuple[]
    for (a,b) in ((2,1), (3,1), (2,3)), year in 0:11
        delta = weights[:,year+1,a] - weights[:,year+1,b]
        years = [0, year, min(year,1)]
        fraction = (years[a] - years[b]) / 11
        @test maximum(abs.(delta - effects .* fraction)) < 1e-10
        lo, hi = quantile(delta, [0.025,0.975])
        push!(rows, (; schedule=regimes[a].name, comparator=regimes[b].name,
                      year, mean_kg=mean(delta), sd_kg=std(delta), lo, hi))
    end
    CSV.write(joinpath(dir,"cessation.csv"), DataFrame(rows))
end
paired()
