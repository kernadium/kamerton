# Authentication/comparison fixtures only: no model/optimizer execution or
# candidate-derived allowance, and no engine selftest judging-policy bypass.
function calibrated_comparison_case(roster; numeric_mode = "bf16")
    core = Kamerton
    context = core._runner_selftest_fixture_context(
        core._runner_selftest_inventory(core._runner_read_selftest_inventory()),
    )
    case_row = only(
        Dict(value.members) for value in Dict(context.manifest.members)["cases"] if
        Dict(value.members)["roster_id"] == roster &&
            Dict(value.members)["numeric_mode"] == numeric_mode
    )
    identity = Dict(case_row["manifest"].members)
    # The ordinary comparison consumes the existing golden suite directly. It
    # does not require generated engine-selftest shared-object staging.
    document = Dict(
        core._parse_json(core._runner_selftest_bytes(context.suite_root, identity)).members,
    )
    artifacts = Dict(
        Dict(value.members)["role"] => Dict(value.members) for
        value in document["artifacts"]
    )
    source = (; document, artifacts)
    return (; context, source, identity)
end

"""The declared Julia ROCm route; the canonical judge does not depend on the route."""
function calibrated_gpu_execution()
    core = Kamerton
    route = only(
        row for row in core._runner_declared_execution_routes("julia") if
        row["device_id"] == "gfx1151"
    )
    return core._runner_execution(core._parse_json(core._canonical_json(route)))
end

"""Build the BF16 fixture for the backend actually under test; the reference answers stay fixed."""
function calibrated_execution_for_backend(backend)
    capabilities = Kamerton.backend_capabilities(backend)
    if capabilities.backend_kind === :reactant
        capabilities.reactant_backend == "rocm" && return calibrated_gpu_execution()
        capabilities.reactant_backend == "cpu" || error("unexpected Reactant device")
        backend_id, profile = "reactant_xla", "native_resident_phase"
    elseif capabilities.backend_kind in (:cpu_blas, :host_fallback)
        # The independent host test backend consumes the same CPU fixture as OpenBLAS.
        backend_id, profile = "cpu_blas", "capability_query"
    else
        error("no calibrated route for $(capabilities.backend_kind)")
    end
    route = only(
        row for row in Kamerton._runner_declared_execution_routes("julia") if
        row["device_id"] == "cpu" &&
            row["backend_id"] == backend_id &&
            row["configuration_id"] == profile &&
            row["compute_dtype"] == "bf16"
    )
    return Kamerton._runner_execution(Kamerton._parse_json(Kamerton._canonical_json(route)))
end

function calibrated_optimizer_fixture(roster, phase, execution = calibrated_gpu_execution())
    core = Kamerton
    context, source, identity = calibrated_comparison_case(roster)
    configuration = core._runner_selftest_configuration(context, source, execution)
    references = Tuple(
        name => source.artifacts[phase*"_next_"*role] for (name, role) in (
            ("parameters", "parameters"),
            ("optimizer_state", "optimizer_state"),
            ("optimizer_state_tensorpack", "optimizer_state_tensorpack"),
            ("neuron_reset_ledger", "neuron_reset_ledger"),
        )
    )
    golden = core._runner_selftest_optimizer_state(context, configuration, references)
    tolerance = source.artifacts[phase*"_optimizer_tolerance"]
    wrapper = Dict(
        core._tolerance_json_numbers(
            core._parse_json(core._runner_selftest_bytes(context.suite_root, tolerance)),
        ).members,
    )
    scope = (;
        source_root = INITIALIZATION_REPOSITORY_ROOT,
        case_id = source.document["case_id"],
        roster_id = source.document["roster_id"],
        case_manifest_sha256 = identity["sha256"],
        phase_id = phase,
        numeric_mode = "bf16",
    )
    return (;
        context,
        source,
        manifest_bytes = core._runner_selftest_bytes(context.suite_root, identity),
        configuration,
        golden,
        scope,
        tolerance,
        tolerance_bytes = core._runner_selftest_bytes(context.suite_root, tolerance),
        asset = Dict(wrapper["payload"].members),
    )
end

function calibrated_optimizer_transport(bytes)
    return Dict(
        "payload_hex" => bytes2hex(bytes),
        "byte_count" => length(bytes),
        "sha256" => bytes2hex(Kamerton.sha256(bytes)),
    )
end

function calibrated_optimizer_logical_pack(parameters, state, asset)
    core = Kamerton
    plan = Tuple(entry.descriptor for entry in parameters)
    groups, beta_rows = core._tolerance_optimizer_groups(asset, plan)
    records = TensorRecord[]
    for index in eachindex(plan)
        stored = state.optimizer_state.parameter_states[index]
        values = (
            parameter_values(parameters[index]),
            Float32.(core._tolerance_moment_values(stored.first_moment)),
            Float32.(core._tolerance_moment_values(stored.second_moment)),
        )
        for (group, payload) in zip(groups, values)
            push!(
                records,
                TensorRecord(;
                    name = group[index]["comparison_id"],
                    dtype = core.FP32,
                    shape = plan[index].shape.dimensions,
                    payload = collect(reinterpret(UInt8, payload)),
                ),
            )
        end
    end
    for (row, field) in
        zip(beta_rows, (:first_beta_product_storage, :second_beta_product_storage))
        values = core._float32_values(getfield(state.optimizer_state.cohort_ages, field))
        push!(
            records,
            TensorRecord(;
                name = row["comparison_id"],
                dtype = core.FP32,
                shape = (UInt64(length(values)),),
                payload = collect(reinterpret(UInt8, values)),
            ),
        )
    end
    return write_tensor_pack(records)
end

function calibrated_optimizer_phase_input(fixture, candidate)
    core = Kamerton
    # Reuse existing state/shape/count/q8-binding authentication, not its analytic
    # numerical disposition. Installed engine-selftest refusal stays intact.
    core._tolerance_compare_optimizer_state(
        fixture.asset,
        fixture.configuration,
        fixture.golden,
        candidate,
    )
    golden = calibrated_optimizer_logical_pack(
        fixture.golden.parameters,
        fixture.golden.state,
        fixture.asset,
    )
    observed = calibrated_optimizer_logical_pack(
        candidate.parameter_registry,
        candidate.state_and_ledger,
        fixture.asset,
    )
    return Dict(
        "case_id" => fixture.scope.case_id,
        "roster_id" => fixture.scope.roster_id,
        "case_manifest_sha256" => fixture.scope.case_manifest_sha256,
        "manifest" => calibrated_optimizer_transport(fixture.manifest_bytes),
        "phase_id" => fixture.scope.phase_id,
        "numeric_mode" => fixture.scope.numeric_mode,
        "asset" => calibrated_optimizer_transport(fixture.tolerance_bytes),
        "golden" => calibrated_optimizer_transport(golden),
        "candidate" => calibrated_optimizer_transport(observed),
        "update_count" =>
            string(candidate.state_and_ledger.optimizer_state.cohort_ages.update_count),
    )
end

isdefined(@__MODULE__, :CALIBRATED_COMPARISON_PYTHON) || (
    const CALIBRATED_COMPARISON_PYTHON =
        joinpath(INITIALIZATION_REPOSITORY_ROOT, ".venv", "bin", "python")
)
isdefined(@__MODULE__, :CALIBRATED_OPTIMIZER_JUDGE) ||
    include("calibrated_optimizer_judge_support.jl")

calibrated_optimizer_judge(phases) =
    calibrated_comparison_judge(phases, CALIBRATED_OPTIMIZER_JUDGE)

function calibrated_comparison_judge(phases, judge_source)
    isempty(phases) && error("ordinary comparison has no phases")
    command = Cmd([
        CALIBRATED_COMPARISON_PYTHON,
        "-c",
        judge_source,
        INITIALIZATION_REPOSITORY_ROOT,
    ])
    command = addenv(
        command,
        "PYTHONPATH" =>
            joinpath(INITIALIZATION_REPOSITORY_ROOT, "canonical-reference", "src"),
        "PYTHONDONTWRITEBYTECODE" => "1",
        "PYTHONNOUSERSITE" => "1",
        "OPENBLAS_NUM_THREADS" => "1",
    )
    request = Kamerton._canonical_json(phases)
    response = read(pipeline(command; stdin = IOBuffer(request)), String)
    results =
        Tuple(Dict(value.members) for value in Kamerton._parse_json(codeunits(response)))
    length(results) == length(phases) || error("ordinary judge omitted a phase")
    return results
end

function ordinary_optimizer_comparison_products(roster, index, executor, execution)
    phase = "apply" * lpad(string(index), 2, '0')
    fixture = calibrated_optimizer_fixture(roster, phase, execution)
    first, repeated = (
        Kamerton._runner_selftest_optimizer_product(
            fixture.context,
            fixture.source,
            fixture.configuration,
            index,
            executor,
        ) for _ = 1:2
    )
    return (;
        fixture,
        first,
        repeated,
        transport = calibrated_optimizer_phase_input(fixture, first.candidate),
    )
end

"""
Run each ordinary optimizer phase twice on one route, then the ONE canonical judge.

Own-route repeats stay exact; per-role successes never hide existing refusals. Developer
isolated phases import canonical gradient bytes; they are not standalone CLI qualification.
"""
function assert_ordinary_optimizer_calibrated(executor, execution)
    core = Kamerton
    cases =
        (("1-adv", 1), ((roster, index) for roster in ("2a", "2b", "3") for index = 1:4)...)
    products = Tuple(
        ordinary_optimizer_comparison_products(roster, index, executor, execution) for
        (roster, index) in cases
    )
    results = calibrated_optimizer_judge(Tuple(product.transport for product in products))
    @test length(results) == length(cases) == 13
    for ((_, index), product, result) in zip(cases, products, results)
        first, repeated = product.first.candidate, product.repeated.candidate
        model = product.fixture.configuration.model_configuration
        @test write_tensor_pack(core._engine_state_records(first.parameter_registry)) ==
              write_tensor_pack(core._engine_state_records(repeated.parameter_registry))
        @test write_tensor_pack(
            core._optimizer_state_records(first.state_and_ledger.optimizer_state, model),
        ) == write_tensor_pack(
            core._optimizer_state_records(repeated.state_and_ledger.optimizer_state, model),
        )
        @test first.state_and_ledger.optimizer_state.cohort_ages.update_count ==
              UInt64(index)
        @test isempty(result["exact_failure_reason_ids"])
        @test length(result["comparisons"]) ==
              3length(product.fixture.golden.parameters) + 2
        assert_calibrated_comparison_pass(result)
        @test Dict(result["judge_source_identity"].members)["norm2.py"] ==
              CALIBRATED_NORM2_SOURCE_SHA256
    end
    return results
end
