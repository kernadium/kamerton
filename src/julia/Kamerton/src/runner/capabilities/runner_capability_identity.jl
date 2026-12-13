"""
Ordinary `capabilities` (PROTOCOL-001) for the Julia routes: one executed assessment, its
create-once `capability_evidence` artifact, then the report. The fourth envelope member binds
the source-declared roster expanded from authenticated common inventory without execution. The report
provenance is the closed five members (report_rules/11); the producer identity is bound by the
evidence and by every evidence reference.
"""

const _RUNNER_CAPABILITY_BATTERY_REVISION = "julia-strict-scalar-v1"

# Derived: the dtype-presence probe converts 1.5, exact in every denominator dtype. Its canonical
# encodings follow from IEEE 754 binary32 and bfloat16's upper binary32 half
# (sign 0, unbiased exponent 0, fraction 0.1b); changing the probe changes both words.
const _RUNNER_DTYPE_PROBE_EXPECTED = (UInt64(0x3fc0), UInt64(0x3fc00000))

"""Where the capability request and report were addressed, relative to the request directory."""
struct _RunnerCapabilityInvocation
    request_file::String
    report_file::String
end




function _runner_capability_argv(
    ::AbstractRunnerExecutor,
    invocation::_RunnerCapabilityInvocation,
)
    return (
        "kamerton-engine-julia",
        "capabilities",
        "--request",
        invocation.request_file,
        "--report",
        invocation.report_file,
    )
end

_runner_capability_word(word::UInt64) = string(word; base = 16, pad = 16)

function _runner_capability_device_document(execution::ExecutionConfiguration, target)
    return Dict{String,Any}(
        "engine_id" => execution.engine_id,
        "backend_id" => execution.backend_id,
        "provider_id" => execution.provider_id,
        "device_id" => execution.device_id,
        "target_identity" =>
            Dict{String,Any}("scheme" => target.scheme, "value" => target.value),
    )
end

function _runner_dtype_probe_rows(observed_words)
    return Any[
        Dict{String,Any}(
            "dtype" => dtype,
            "expected_bits" => _runner_capability_word(_RUNNER_DTYPE_PROBE_EXPECTED[index]),
            "observed_bits" => _runner_capability_word(UInt64(observed_words[index])),
            "passed" =>
                UInt64(observed_words[index]) == _RUNNER_DTYPE_PROBE_EXPECTED[index],
        ) for (index, dtype) in enumerate(_RUNNER_CAPABILITY_DTYPES)
    ]
end

_runner_array_dtype_words(bfloat16_allocation, float32_allocation) = (
    UInt64(reinterpret(UInt16, only(Array(bfloat16_allocation)))),
    UInt64(reinterpret(UInt32, only(Array(float32_allocation)))),
)

"""SHA-256 of the canonical producer identity: source, locks, loaded images and runtime toolchain."""
function _runner_capability_producer_identity(route::Symbol, toolchain)
    producer = _runner_producer_identity(
        _runner_producer_family(route),
        route,
        _runner_source_context(),
        _runner_dependency_locks(route),
        toolchain,
    )
    return bytes2hex(sha256(_canonical_json(producer)))
end
