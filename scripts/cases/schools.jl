# Run julia schools.jl with CausalDynamics, CSV and DataFrames installed.
# Writes trajectories.csv and paired.csv beside this script. The school-level projections
# use assumed parameters. They do not refit the trial regressions.
using CausalDynamics, Random, Statistics, CSV, DataFrames
# Calibrated to Miguel & Kremer (2004) semi-annual (6-month step) school-level parameters:
# - Endemic baseline moderate-to-heavy helminth prevalence: ~0.52 (Group 2 untreated)
# - Endemic baseline school participation: ~0.75
# - Group 1 prevalence after 1 year of treatment: ~0.27; direct attendance gain: ~0.075
# - 0-3 km neighbourhood externality: ~0.03-0.05 attendance gain
# - Semi-annual albendazole/praziquantel clearance efficacy: 0.72
# - Environmental egg-reservoir decay: 0.45 per 6-month step
const MK_MDA_EFFICACY = 0.72
const MK_RESERVOIR_DECAY = 0.45
const MK_NATURAL_CLEARANCE = 0.44
const MK_ENDEMIC_PREVALENCE = 0.52
const MK_ENDEMIC_RESERVOIR = 0.52
const MK_ENDEMIC_ATTENDANCE = 0.75

# Spatial coupling weights for environmental shedding (sum to 1.0 of reservoir decay):
# 20% local pupil shedding, 64% 0-3 km neighbourhood, 16% 3-6 km attenuated neighbourhood.
const MK_WEIGHT_LOCAL = 0.20
const MK_WEIGHT_NEAR = 0.64
const MK_WEIGHT_FAR = 0.16
const MK_FAR_COVERAGE_RATIO = 0.50

# Reinfection rate calibrated so endemic equilibrium holds exactly at I = E = 0.52.
const MK_REINFECTION_RATE = (MK_NATURAL_CLEARANCE * MK_ENDEMIC_PREVALENCE) /
    (MK_ENDEMIC_RESERVOIR * (1 - (1 - MK_NATURAL_CLEARANCE) * MK_ENDEMIC_PREVALENCE))

# Attendance persistence and infection burden slope calibrated to A_eq = 0.75 at I_eq = 0.52.
const MK_ATTENDANCE_MEMORY = 0.18
const MK_INFECTION_ATTENDANCE_SLOPE = 0.35
const MK_BASELINE_POTENTIAL_ATTENDANCE = MK_ENDEMIC_ATTENDANCE + MK_INFECTION_ATTENDANCE_SLOPE * MK_ENDEMIC_PREVALENCE

# Semi-annual school-level innovation scales.
const MK_SIGMA_RESERVOIR = 0.020
const MK_SIGMA_INFECTION = 0.035
const MK_SIGMA_ATTENDANCE = 0.025

"""
    miguel_kremer_temporal_spec() -> TemporalDAGSpec

Return the time-invariant `TemporalDAGSpec` matching the lag structure of
[`miguel_kremer_cdm`](@ref):

- `:mda_near(t - 1) -> :reservoir(t)` (lag 1 neighbourhood treatment spillover)
- `:reservoir(t - 1) -> :reservoir(t)` (lag 1 environmental egg persistence)
- `:infection(t - 1) -> :reservoir(t)` (lag 1 local shedding)
- `:infection(t - 1) -> :infection(t)` (lag 1 surviving worm burden)
- `:mda_local(t) -> :infection(t)` (lag 0 local MDA clearance)
- `:reservoir(t) -> :infection(t)` (lag 0 reinfection from reservoir)
- `:attendance(t - 1) -> :attendance(t)` (lag 1 school-term persistence)
- `:infection(t) -> :attendance(t)` (lag 0 morbidity effect on participation)
"""
function miguel_kremer_temporal_spec()
    nodes = [
        TemporalNodeSpec(:mda_local; value_representation = :event, causal_role = :assigned),
        TemporalNodeSpec(:mda_near; value_representation = :attribute, causal_role = :assigned),
        TemporalNodeSpec(:reservoir; value_representation = :state, causal_role = :latent),
        TemporalNodeSpec(:infection; value_representation = :state),
        TemporalNodeSpec(:attendance; value_representation = :state, causal_role = :outcome),
    ]
    edges = [
        (:mda_near, :reservoir, 1),
        (:reservoir, :reservoir, 1),
        (:infection, :reservoir, 1),
        (:infection, :infection, 1),
        (:mda_local, :infection, 0),
        (:reservoir, :infection, 0),
        (:attendance, :attendance, 1),
        (:infection, :attendance, 0),
    ]
    return TemporalDAGSpec(; entity = :school, nodes, edges)
end

"""
    miguel_kremer_cdm() -> DiscreteTimeCDM

Construct the semi-annual (6-month step) coupled helminth transmission and
school-attendance `DiscreteTimeCDM`. Occasion `1` is baseline `t = 0`, and
occasions `2:(horizon + 1)` advance model steps `t = 1:horizon`.
"""
function miguel_kremer_cdm()
    c_local = MK_RESERVOIR_DECAY * MK_WEIGHT_LOCAL
    c_near = MK_RESERVOIR_DECAY * MK_WEIGHT_NEAR
    c_far = MK_RESERVOIR_DECAY * MK_WEIGHT_FAR

    initialise = _ -> (
        mda_local = 0.0,
        mda_near = 0.0,
        reservoir = MK_ENDEMIC_RESERVOIR,
        infection = MK_ENDEMIC_PREVALENCE,
        attendance = MK_ENDEMIC_ATTENDANCE,
    )

    sample_noise = (rng, _, _) -> (
        eps_reservoir = MK_SIGMA_RESERVOIR * randn(rng),
        eps_infection = MK_SIGMA_INFECTION * randn(rng),
        eps_attendance = MK_SIGMA_ATTENDANCE * randn(rng),
    )

    step = (state, occasion, noise, intervention) -> begin
        mda_local = Float64(intervention_value(intervention, :mda_local, occasion, 0.0))
        mda_near = Float64(intervention_value(intervention, :mda_near, occasion, 0.0))

        # Neighbourhood shedding reflects 0-3 km coverage and attenuated 3-6 km coupling.
        near_factor = max(0.0, (1 - MK_MDA_EFFICACY * state.mda_near) * (1 - 0.50 * state.mda_near))
        far_factor = max(0.0, 1 - MK_MDA_EFFICACY * MK_FAR_COVERAGE_RATIO * state.mda_near)
        reservoir = clamp(
            (1 - MK_RESERVOIR_DECAY) * state.reservoir +
            c_local * state.infection +
            c_near * MK_ENDEMIC_PREVALENCE * near_factor +
            c_far * MK_ENDEMIC_PREVALENCE * far_factor +
            noise.eps_reservoir,
            0.0, 1.0,
        )

        post_mda_infection = (1 - MK_NATURAL_CLEARANCE) * (1 - MK_MDA_EFFICACY * mda_local) * state.infection
        infection = clamp(
            post_mda_infection +
            MK_REINFECTION_RATE * reservoir * (1 - post_mda_infection) +
            noise.eps_infection,
            0.0, 1.0,
        )

        target_attendance = MK_BASELINE_POTENTIAL_ATTENDANCE - MK_INFECTION_ATTENDANCE_SLOPE * infection
        attendance = clamp(
            (1 - MK_ATTENDANCE_MEMORY) * target_attendance +
            MK_ATTENDANCE_MEMORY * state.attendance +
            noise.eps_attendance,
            0.0, 1.0,
        )

        (; mda_local, mda_near, reservoir, infection, attendance)
    end

    return DiscreteTimeCDM(
        [:mda_local, :mda_near, :reservoir, :infection, :attendance];
        initialise, sample_noise, step,
    )
end

"""
    miguel_kremer_regimes(horizon=10)

Build the five 6-month policy schedules over `t = 0:horizon` (length `horizon + 1`,
with index `1` representing baseline `t = 0` where treatment is zero).

In `stepped_wedge_spillover`, the Group 3 school receives no local MDA in Years 1-2
(`t = 1:4`) while 0-3 km neighbourhood coverage rises (`0.33` in Year 1, `0.67` in
Year 2), then phases into biannual treatment from Year 3 (`t = 5:10`, `mda_near = 0.80`).
"""
function miguel_kremer_regimes(horizon::Int = 10)
    steps = 1:horizon
    schedules = [
        ("endemic", zeros(horizon), zeros(horizon)),
        ("single_pulse", [t == 1 ? 1.0 : 0.0 for t in steps], [t == 1 ? 0.5 : 0.0 for t in steps]),
        ("local_only_annual", [isodd(t) ? 1.0 : 0.0 for t in steps], zeros(horizon)),
        (
            "stepped_wedge_spillover",
            [t >= 5 ? 1.0 : 0.0 for t in steps],
            [t <= 2 ? 0.33 : (t <= 4 ? 0.67 : 0.80) for t in steps],
        ),
        ("coordinated_biannual", ones(horizon), fill(0.80, horizon)),
    ]
    return [
        (
            name = name,
            intervention = CausalDynamics.do_sequence(
                :mda_local => vcat(0.0, local_sched),
                :mda_near => vcat(0.0, near_sched),
            ),
        )
        for (name, local_sched, near_sched) in schedules
    ]
end

function _paired_contrast_stats(
    contrast::String,
    target_regime::String,
    reference_regime::String,
    step::Int,
    target_series::NamedTuple,
    target_idx::Int,
    ref_series::NamedTuple,
    ref_idx::Int,
    n_draws::Int,
)
    d_res = @view(target_series.reservoir[:, target_idx]) .- @view(ref_series.reservoir[:, ref_idx])
    d_inf = @view(target_series.infection[:, target_idx]) .- @view(ref_series.infection[:, ref_idx])
    d_att = @view(target_series.attendance[:, target_idx]) .- @view(ref_series.attendance[:, ref_idx])
    inv_sqrt_n = 1.0 / sqrt(n_draws)
    return (
        contrast = contrast,
        target_regime = target_regime,
        reference_regime = reference_regime,
        step = step,
        year = step / 2,
        delta_reservoir = Statistics.mean(d_res),
        se_reservoir = Statistics.std(d_res) * inv_sqrt_n,
        delta_infection = Statistics.mean(d_inf),
        se_infection = Statistics.std(d_inf) * inv_sqrt_n,
        infection_lo = quantile(d_inf, .025),
        infection_hi = quantile(d_inf, .975),
        attendance_lo = quantile(d_att, .025),
        attendance_hi = quantile(d_att, .975),
        delta_attendance = Statistics.mean(d_att),
        se_attendance = Statistics.std(d_att) * inv_sqrt_n,
    )
end

"""
    miguel_kremer_cdm_experiment(; n_draws=2_000, seed=2026, horizon=10)

Run paired shared-`U` Monte Carlo counterfactuals across all five regimes over
`t = 0:horizon`, returning trajectory and paired-contrast tables.
"""
function miguel_kremer_cdm_experiment(; n_draws::Int = 2_000, seed::Int = 2026, horizon::Int = 10)
    n_draws ≥ 2 || throw(ArgumentError("n_draws must be ≥ 2"))
    horizon ≥ 10 || throw(ArgumentError("horizon must be ≥ 10 for 5-year evaluation"))

    cdm = miguel_kremer_cdm()
    regimes = miguel_kremer_regimes(horizon)
    n_steps = horizon + 1
    rng = Xoshiro(seed)

    storage = Dict(
        r.name => (
            reservoir = Matrix{Float64}(undef, n_draws, n_steps),
            infection = Matrix{Float64}(undef, n_draws, n_steps),
            attendance = Matrix{Float64}(undef, n_draws, n_steps),
        )
        for r in regimes
    )

    for draw in 1:n_draws
        factual = CausalDynamics.simulate(cdm, n_steps; rng)
        for r in regimes
            cf = CausalDynamics.counterfactual(cdm, factual.noise; intervention = r.intervention)
            mat = storage[r.name]
            mat.reservoir[draw, :] .= cf.series[:reservoir]
            mat.infection[draw, :] .= cf.series[:infection]
            mat.attendance[draw, :] .= cf.series[:attendance]
        end
    end

    inv_sqrt_n = 1.0 / sqrt(n_draws)
    trajectories = NamedTuple[]
    for r in regimes
        mat = storage[r.name]
        for step in 0:horizon
            col = step + 1
            res_col = @view(mat.reservoir[:, col])
            inf_col = @view(mat.infection[:, col])
            att_col = @view(mat.attendance[:, col])
            push!(trajectories, (
                regime = r.name,
                step = step,
                year = step / 2,
                mean_reservoir = Statistics.mean(res_col),
                mean_infection = Statistics.mean(inf_col),
                se_infection = Statistics.std(inf_col) * inv_sqrt_n,
                mean_attendance = Statistics.mean(att_col),
                se_attendance = Statistics.std(att_col) * inv_sqrt_n,
            ))
        end
    end

    milestones = (2, 4, 10) # Year 1 (t=2), Year 2 (t=4), Year 5 (t=10)
    contrasts = NamedTuple[]
    endemic_mat = storage["endemic"]

    for r in regimes
        r.name == "endemic" && continue
        mat = storage[r.name]
        for step in 1:horizon
            col = step + 1
            push!(contrasts, _paired_contrast_stats(
                "$(r.name)_vs_endemic", r.name, "endemic", step,
                mat, col, endemic_mat, col, n_draws,
            ))
        end
    end

    # Joint change in treatment frequency and nearby coverage.
    coord_mat = storage["coordinated_biannual"]
    local_mat = storage["local_only_annual"]
    for step in 1:horizon
        col = step + 1
        push!(contrasts, _paired_contrast_stats(
            "joint_change", "coordinated_biannual", "local_only_annual", step,
            coord_mat, col, local_mat, col, n_draws,
        ))
    end

    # Reinfection bounce-back: single_pulse at Year 5 (t=10) minus Year 1 (t=2).
    pulse_mat = storage["single_pulse"]
    push!(contrasts, _paired_contrast_stats(
        "bounce_back", "single_pulse_y5", "single_pulse_y1", 10,
        pulse_mat, 11, pulse_mat, 3, n_draws,
    ))

    return (
        n_draws = n_draws,
        seed = seed,
        horizon = horizon,
        trajectories = DataFrame(trajectories),
        contrasts = DataFrame(contrasts),
    )
end


result = miguel_kremer_cdm_experiment()
@assert nrow(result.contrasts) == 51
@assert all(iszero, result.trajectories.se_attendance[result.trajectories.step .== 0])
for row in eachrow(result.contrasts)
    for outcome in (:infection, :attendance)
        function level(name, t)
            series = result.trajectories
            index = only(findall((series.regime .== name) .& (series.step .== t)))
            series[index, Symbol(:mean_, outcome)]
        end
        difference = row.contrast == "bounce_back" ?
            level("single_pulse",10) - level("single_pulse",2) :
            level(row.target_regime,row.step) - level(row.reference_regime,row.step)
        @assert abs(difference - row[Symbol(:delta_, outcome)]) < 1e-12
        @assert row[Symbol(outcome,:_lo)] <= row[Symbol(outcome,:_hi)]
    end
end
CSV.write(joinpath(@__DIR__, "trajectories.csv"), result.trajectories)
CSV.write(joinpath(@__DIR__, "paired.csv"), result.contrasts)
