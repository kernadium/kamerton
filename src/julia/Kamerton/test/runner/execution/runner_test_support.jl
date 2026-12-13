module RunnerTestSupport

using SHA
using Kamerton

import Kamerton:
    _canonical_json, _execute_runner_request, artifact_exists, publish_create_once!

export TestExecutor,
    TestWriter,
    artifact_document,
    declaration,
    execution_document,
    input_reference,
    make_dispatch,
    make_request,
    request_document,
    result_for_request,
    test_capability_authority,
    TEST_CAPABILITY_TARGET_VALUE

mutable struct TestWriter <: AbstractRunnerArtifactWriter
    lock::ReentrantLock
    artifacts::Dict{String,String}
    publication_orders::Vector{Vector{String}}
    fail_before_commit::Bool
    corrupt_receipt::Bool
end

TestWriter(; fail_before_commit = false, corrupt_receipt = false) = TestWriter(
    ReentrantLock(),
    Dict{String,String}(),
    Vector{Vector{String}}(),
    fail_before_commit,
    corrupt_receipt,
)

function artifact_exists(writer::TestWriter, destination::AbstractString)
    return lock(writer.lock) do
        haskey(writer.artifacts, String(destination))
    end
end

function publish_create_once!(
    writer::TestWriter,
    output_directory::AbstractString,
    writes::Tuple,
)
    return lock(writer.lock) do
        all(write -> startswith(write.destination, String(output_directory)), writes) ||
            throw(RunnerError(:output_commit_failed, "fixture path escapes root"))
        writer.fail_before_commit &&
            throw(RunnerError(:output_commit_failed, "fixture refused before commit"))
        any(write -> haskey(writer.artifacts, write.destination), writes) &&
            throw(RunnerError(:output_commit_failed, "fixture destination exists"))
        candidate = copy(writer.artifacts)
        for write in writes
            candidate[write.destination] = write.bytes
        end
        receipts = map(writes) do write
            digest = bytes2hex(sha256(codeunits(write.bytes)))
            RunnerArtifactWriteReceipt(
                write.destination,
                UInt64(ncodeunits(write.bytes)),
                writer.corrupt_receipt ? repeat("0", 64) : digest,
            )
        end
        writer.artifacts = candidate
        push!(writer.publication_orders, [write.destination for write in writes])
        return Tuple(receipts)
    end
end

mutable struct TestExecutor <: AbstractRunnerExecutor
    exit_codes::Dict{String,Int}
    outputs::Dict{String,Tuple}
    calls::Vector{String}
    cancel_source::Union{Nothing,OrderedBatchCancellationSource}
    cancel_after_request::Union{Nothing,String}
    corrupt_request_sha::Bool
    corrupt_refusal_predicate::Bool
    result_overrides::Dict{String,RunnerExecutionResult}
end

TestExecutor(;
    exit_codes = Dict{String,Int}(),
    outputs = Dict{String,Tuple}(),
    cancel_source = nothing,
    cancel_after_request = nothing,
    corrupt_request_sha = false,
    corrupt_refusal_predicate = false,
    result_overrides = Dict{String,RunnerExecutionResult}(),
) = TestExecutor(
    exit_codes,
    outputs,
    String[],
    cancel_source,
    cancel_after_request,
    corrupt_request_sha,
    corrupt_refusal_predicate,
    result_overrides,
)

function execution_document(execution::ExecutionConfiguration)
    return Dict{String,Any}(
        "engine_id" => execution.engine_id,
        "backend_id" => execution.backend_id,
        "provider_id" => execution.provider_id,
        "configuration_id" => execution.configuration_id,
        "target_id" => execution.target_id,
        "device_id" => execution.device_id,
        "master_dtype" => String(execution.master_dtype),
        "compute_dtype" => String(execution.compute_dtype),
        "accumulation_dtype" => String(execution.accumulation_dtype),
        "storage_dtype" => String(execution.storage_dtype),
        "materialization_permission" => execution.materialization_permission,
    )
end

function artifact_document(reference::RunnerArtifactReference)
    return Dict{String,Any}(
        "name" => reference.name,
        "contract_id" => reference.contract_id,
        "media_type" => reference.media_type,
        "path" => reference.path,
        "byte_count" => string(reference.byte_count),
        "sha256" => reference.sha256,
    )
end

function output_document(output::RunnerOutputDeclaration)
    return Dict{String,Any}(
        "name" => output.name,
        "contract_id" => output.contract_id,
        "media_type" => output.media_type,
        "path" => output.path,
    )
end

function request_document(;
    engine_id = "julia_test",
    request_id = "request-1",
    verb = "selftest",
    output_directory = "out",
    allow_substitution = false,
    configuration = Dict{String,Any}(),
    inputs = (),
    expected_outputs = (),
)
    execution = ExecutionConfiguration(
        engine_id = engine_id,
        backend_id = "cpu_blas",
        provider_id = "julia_project_owned_blas",
        configuration_id = "fp32_fixture",
        target_id = "host_cpu",
        device_id = "cpu_0",
        master_dtype = :fp32,
        compute_dtype = :fp32,
        accumulation_dtype = :fp32,
        storage_dtype = :fp32,
        materialization_permission = "host_only",
    )
    return Dict{String,Any}(
        "contract_id" => "kamerton:engine_protocol:1.0",
        "request_id" => request_id,
        "verb" => verb,
        "output_directory" => output_directory,
        "requested_execution" => execution_document(execution),
        "allow_substitution" => allow_substitution,
        "configuration" => configuration,
        "inputs" => [artifact_document(input) for input in inputs],
        "expected_outputs" => [output_document(output) for output in expected_outputs],
    )
end

function make_request(; kwargs...)
    return parse_request(_canonical_json(request_document(; kwargs...)))
end

declaration(name, path) = RunnerOutputDeclaration(
    name,
    "kamerton:test_artifact:1.0",
    "application/octet-stream",
    path,
)

function input_reference(name, path, bytes::AbstractVector{UInt8})
    return RunnerArtifactReference(
        name,
        "kamerton:test_artifact:1.0",
        "application/octet-stream",
        path,
        UInt64(length(bytes)),
        bytes2hex(sha256(bytes)),
    )
end

function report_document(request::RunnerRequest, exit_code::Int, outputs::Tuple)
    status = (
        "success",
        "failed",
        "usage_or_configuration_error",
        "non_finite",
        "io_or_format_error",
        "capability_refused",
    )[exit_code+1]
    return Dict{String,Any}(
        "contract_id" => "kamerton:engine_protocol:1.0",
        "request_id" => request.request_id,
        "request_sha256" => request.sha256,
        "verb" => request.verb,
        "status" => status,
        "exit_code" => exit_code,
        "requested_execution" => execution_document(request.requested_execution),
        "resolved_execution" => execution_document(request.requested_execution),
        "inputs" => [artifact_document(input) for input in request.inputs],
        "outputs" => [artifact_document(output.reference) for output in outputs],
        "refusal" =>
            exit_code == 5 ?
            Dict(
                "reason_code" => "strict_scalar_semantics_not_supported",
                "explanation" => "fixture capability is unavailable",
                "capability_predicate_id" =>
                    "julia_test.cpu_blas.julia_project_owned_blas." *
                    "execution_environment_strict_scalar_semantics",
                "predicate_value" => false,
            ) : nothing,
        "error" =>
            exit_code in 1:4 ?
            Dict("reason_code" => "fixture_failure", "message" => "fixture failure") :
            nothing,
        "capabilities" =>
            request.verb == "capabilities" && exit_code == 0 ? Dict() : nothing,
        "provenance" => Dict("implementation_status" => "test_fixture"),
    )
end

function result_for_request(executor::TestExecutor, request::RunnerRequest)
    exit_code = get(executor.exit_codes, request.request_id, 0)
    outputs = get(executor.outputs, request.request_id, ())
    document = report_document(request, exit_code, outputs)
    executor.corrupt_request_sha && (document["request_sha256"] = repeat("0", 64))
    if executor.corrupt_refusal_predicate
        document["refusal"]["predicate_value"] = true
    end
    return RunnerExecutionResult(exit_code, _canonical_json(document), outputs)
end

function _execute_runner_request(executor::TestExecutor, request::RunnerRequest, ::Tuple)
    push!(executor.calls, request.request_id)
    if executor.cancel_after_request == request.request_id
        cancel(executor.cancel_source::OrderedBatchCancellationSource)
    end
    return get(executor.result_overrides, request.request_id) do
        result_for_request(executor, request)
    end
end

# A syntactically valid host target token that no executing process reports.
const TEST_CAPABILITY_TARGET_VALUE = "[\"x86_64-linux-gnu\",\"test-cpu\"]"

function test_capability_authority(execution::ExecutionConfiguration)
    return RunnerCapabilityAuthority(
        execution;
        target_identity_scheme = "julia_machine_cpu_tuple",
        target_identity_value = TEST_CAPABILITY_TARGET_VALUE,
        producer_identity_sha256 = repeat("a", 64),
        producer_argv = ("julia-capability-probe",),
    )
end

function make_dispatch(
    request::RunnerRequest,
    executor::TestExecutor,
    writer::TestWriter;
    report_name = "report.json",
    authenticated_inputs = (),
    capability_authority = test_capability_authority(request.requested_execution),
)
    return RunnerDispatchRequest(
        request,
        executor,
        writer;
        request_directory = ".",
        report_destination = joinpath("out", report_name),
        authenticated_inputs = authenticated_inputs,
        capability_authority = capability_authority,
    )
end

"""Authenticated original asset only: no candidate products or numerical grading."""
function selftest_retained_tolerance(purpose)
    core = Kamerton
    inventory = core._runner_selftest_inventory(core._runner_read_selftest_inventory())
    context = core._runner_selftest_fixture_context(inventory)
    row = only(
        Dict(Dict(value.members)["row"].members) for
        value in inventory["route_templates"] if
        Dict(value.members)["numeric_mode"] == "bf16" &&
            Dict(Dict(value.members)["row"].members)["purpose"] == purpose
    )
    comparison = Dict(row["comparison"].members)
    reference, declaration, kind = if haskey(comparison, "comparisons")
        payload = Dict(
            core._runner_selftest_json(
                core._runner_selftest_shared_bytes(context, row["input_sha256"]),
            ).members,
        )
        only(payload["source_case_manifests"]),
        first(comparison["comparisons"]),
        "graph_phase_tolerance_v1"
    else
        variant = Dict(first(comparison["variants"]).members)
        step = Dict(first(variant["steps"]).members)
        group = Dict(first(step["groups"]).members)
        variant["source_case_manifest"],
        first(group["comparisons"]),
        "optimizer_apply_tolerance_v1"
    end
    source = core._runner_selftest_case(context, reference)
    identity = Dict(declaration.members)["tolerance_asset_identity"]
    asset = core._runner_selftest_asset(context, source, identity, kind)
    return (; context, row, source, identity, kind, asset)
end

"""Synthetic result carriers only: retained declarations, no native products or grading."""
function selftest_identity_fixture(
    purpose,
    numeric_mode = "bf16";
    execution = make_request().requested_execution,
)
    core = Kamerton
    inventory = core._runner_selftest_inventory(core._runner_read_selftest_inventory())
    template = only(
        Dict(value.members)["row"] for value in inventory["route_templates"] if
        Dict(value.members)["numeric_mode"] == numeric_mode &&
            Dict(Dict(value.members)["row"].members)["purpose"] == purpose
    )
    expected = Dict(template.members)
    source = Dict(expected["comparison"].members)
    source["admitted_route"] = execution_document(execution)
    expected["comparison"] = core._parse_json(core._canonical_json(source))
    observed = deepcopy(source)
    if haskey(observed, "comparisons")
        observed["comparisons"] =
            [selftest_identity_entry(value) for value in observed["comparisons"]]
    else
        observed["variants"] =
            [selftest_identity_variant(value) for value in observed["variants"]]
    end
    evidence = core._parse_json(core._canonical_json(observed))
    verdict, expected_ids, observed_ids =
        core._runner_selftest_numerical_status(expected["comparison"], evidence)
    result = Dict(
        "fixture_id" => expected["fixture_id"],
        "comparison_kind" => "numerical",
        "expected_identity" => expected_ids,
        "observed_identity" => observed_ids,
        "comparison_evidence" => evidence,
        "verdict" => verdict,
    )
    return expected, result
end

function selftest_identity_entry(value)
    declaration = Dict(value.members)
    return merge(
        declaration,
        Dict(
            "observed_pack_identity" => declaration["expected_pack_identity"],
            "tolerance_result" => Dict(
                "status" => "no_evidence",
                "reason_id" => "unresolved_elementary_function_envelope",
                "detail_ids" => ["synthetic_serializer_control_not_engine_evidence"],
            ),
        ),
    )
end

function selftest_identity_variant(value)
    variant = Dict(value.members)
    steps = Any[]
    for value in variant["steps"]
        step = Dict(value.members)
        groups = Any[]
        for value in step["groups"]
            group = Dict(value.members)
            push!(
                groups,
                merge(
                    group,
                    Dict(
                        "comparisons" => [
                            selftest_identity_entry(entry) for entry in group["comparisons"]
                        ],
                    ),
                ),
            )
        end
        push!(
            steps,
            merge(
                step,
                Dict(
                    "groups" => groups,
                    "observed_update_count" => step["exact_update_count"],
                ),
            ),
        )
    end
    return merge(variant, Dict("steps" => steps))
end

end

using .RunnerTestSupport

include("runner_execution_test_support.jl")

"""Stage the request's declared input bytes for an actual fresh-process invocation."""
function stage_runner_process_inputs(directory, request, sources)
    mkpath(joinpath(directory, request.output_directory))
    request_path = joinpath(directory, "request.json")
    write(request_path, request.canonical_json)
    for source in sources
        write(joinpath(directory, source.reference.path), source.bytes)
    end
    return request_path
end

function public_julia_runner_command(
    verb,
    request_path;
    env = (),
    report = "out/report.json",
)
    package = normpath(joinpath(@__DIR__, "../../.."))
    entrypoint = joinpath(package, "bin", "julia.jl")
    project = joinpath(package, "environments", "reactant")
    prefix = `$(Base.julia_cmd()) --optimize=2 --startup-file=no --project=$project $entrypoint`
    command = `$prefix $verb --request $request_path --report $report`
    return isempty(env) ? command : addenv(command, env...)
end

"""Compare at the launcher's BLAS thread count, then restore the calling test's policy."""
function with_host_launcher_blas(run_case::Function)
    blas = Kamerton.LinearAlgebra.BLAS
    saved_threads = blas.get_num_threads()
    saved_basis = Kamerton._CPU_BLAS_THREADS_BASIS_STATE[]
    try
        Kamerton._cpu_blas_use_available_cpus!()
        return run_case()
    finally
        blas.set_num_threads(saved_threads)
        Kamerton._CPU_BLAS_THREADS_BASIS_STATE[] = saved_basis
    end
end

function run_fresh_host_runner_case(verb, request, sources, run_in_process; env = ())
    build = joinpath(Kamerton._runner_repository_root(), "build")
    mkpath(build)
    return mktempdir(build) do in_process_directory
        mktempdir(build) do fresh_directory
            expected = with_host_launcher_blas() do
                run_in_process(request, sources, in_process_directory)
            end
            request_path = stage_runner_process_inputs(fresh_directory, request, sources)
            process =
                captured_test_process(public_julia_runner_command(verb, request_path; env))
            actual = Dict(
                name => read(joinpath(fresh_directory, "out", name)) for
                name in readdir(joinpath(fresh_directory, "out"))
            )
            return (; expected, process, actual)
        end
    end
end
