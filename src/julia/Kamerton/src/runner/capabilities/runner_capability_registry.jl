function _require_runner_capability_producer_arguments(arguments)
    !isempty(arguments) ||
        throw(RunnerError(:invalid_request, "capability producer argv must be nonempty"))
    all(arguments) do argument
        argument isa AbstractString &&
            !isempty(strip(argument)) &&
            !occursin('\0', argument)
    end || throw(
        RunnerError(
            :invalid_request,
            "capability producer argv contains an invalid argument",
        ),
    )
    return nothing
end

const _RUNNER_CAPABILITY_EVIDENCE_SCHEMA = "kamerton.julia_capability_evidence/v1"
const _RUNNER_REACTANT_CAPABILITY_EVIDENCE_SCHEMA = "kamerton.julia_reactant_capability_evidence/v1"
const _RUNNER_CAPABILITY_DTYPES = ("bf16", "fp32") # Capability evidence only; converters retain FP16.
const _RUNNER_DTYPE_PREDICATE_KINDS =
    ("type_present", "library_accelerated", "native_matrix_core_on_this_device")
const _RUNNER_DTYPE_FALSE_REASONS = (
    "dtype_not_present",
    "library_acceleration_not_supported",
    "native_matrix_core_not_supported_on_this_device",
)
# Retained stamped wire spelling, not a selectable scalar graph route. This
# predicate tests elementary execution-environment arithmetic, not BLAS exactness.
# Rename the wire only in the next authorized capability-contract revision.
const _RUNNER_ENVIRONMENT_MATH_KIND = "execution_environment_strict_scalar_semantics"
const _RUNNER_VECTOR_ROUTE_KIND = "vector_instruction_route_present"
const _RUNNER_SHARED_MEMORY_ROUTE_KIND = "software_managed_shared_memory_route_present"
const _RUNNER_TARGET_IDENTITY_KIND = "target_identity_observed"
const _RUNNER_TARGET_NOT_OBSERVED_REASON = "target_identity_not_observed"

# Existing PROTOCOL target schemes; the source-declared provider/device route chooses one.
# CPU uses the host tuple, never a fabricated HIP target or a new outer-protocol scheme.
const _RUNNER_HOST_TARGET_SCHEME = _HOST_TARGET_IDENTITY_SCHEME
const _RUNNER_DEVICE_TARGET_SCHEME = "hip_gcn_arch_name"
const _RUNNER_CAPABILITY_TARGET_SCHEMES =
    (_RUNNER_DEVICE_TARGET_SCHEME, _RUNNER_HOST_TARGET_SCHEME)

struct _RunnerCapabilityRegistration
    provider_route_id::String
    dtype::Union{Nothing,String}
    predicate_kind::String
    predicate_id::String
    evaluation_classification::String
    unsupported_reason_code::String
end

mutable struct _RunnerCapabilityAuthorityToken end
const _RUNNER_CAPABILITY_AUTHORITY_TOKEN = _RunnerCapabilityAuthorityToken()

const _RunnerTargetIdentity = NamedTuple{(:scheme, :value),Tuple{String,String}}

"""
Trusted engine composition data used to authenticate capability results and refusals. The target
identity is the observation admitted for this route, or `nothing` when the device route did not
observe its resolved device; such a refusal-only authority carries no producer identity, and only
a refusal can be authenticated with it.
"""
struct RunnerCapabilityAuthority
    requested_execution::ExecutionConfiguration
    provider_route_id::String
    registrations::Tuple
    target_scheme::String
    target_identity::Union{Nothing,_RunnerTargetIdentity}
    producer_identity_sha256::Union{Nothing,String}
    producer_argv::Tuple

    function RunnerCapabilityAuthority(
        requested_execution::ExecutionConfiguration,
        provider_route_id::String,
        registrations::Tuple,
        target_scheme::String,
        target_identity::Union{Nothing,_RunnerTargetIdentity},
        producer_identity_sha256::Union{Nothing,String},
        producer_argv::Tuple,
        token::_RunnerCapabilityAuthorityToken,
    )
        token === _RUNNER_CAPABILITY_AUTHORITY_TOKEN || throw(
            RunnerError(:invalid_request, "capability authority construction is internal"),
        )
        return new(
            requested_execution,
            provider_route_id,
            registrations,
            target_scheme,
            target_identity,
            producer_identity_sha256,
            producer_argv,
        )
    end
end

function _runner_provider_route(execution::ExecutionConfiguration)
    return join((execution.engine_id, execution.backend_id, execution.provider_id), ".")
end

"""The route's registered target-identity scheme: static composition data, never an observation."""
function _runner_capability_route_scheme(execution::ExecutionConfiguration)
    execution.backend_id == "cpu_blas" && return _RUNNER_HOST_TARGET_SCHEME
    if execution.backend_id == "reactant_xla"
        declaration =
            _julia_matching_execution_declaration(execution, (:reactant, :reactant_cpu))
        declaration === nothing &&
            throw(CapabilityRefused("reactant_device_optimizer_backend_unsupported"))
        return declaration.route === :reactant_cpu ? _RUNNER_HOST_TARGET_SCHEME :
               _RUNNER_DEVICE_TARGET_SCHEME
    end
    throw(
        RunnerError(
            :invalid_request,
            "capability route has no registered target-identity scheme",
        ),
    )
end

_runner_capability_device_route(authority::RunnerCapabilityAuthority) =
    authority.target_scheme == _RUNNER_DEVICE_TARGET_SCHEME

function _runner_capability_registration(
    provider_route::String,
    dtype::Union{Nothing,String},
    kind::String,
    classification::String,
    reason::String,
)
    predicate_id = join(filter(!isnothing, (provider_route, dtype, kind)), ".")
    return _RunnerCapabilityRegistration(
        provider_route,
        dtype,
        kind,
        predicate_id,
        classification,
        reason,
    )
end

"""
Route predicate registrations. The CPU BLAS route registers its elementary arithmetic battery and
two route-absence facts of its compiled code.
"""
function _runner_capability_registrations(provider_route::String)
    provider_rows = (
        (
            _RUNNER_ENVIRONMENT_MATH_KIND,
            "runtime_query",
            "strict_scalar_semantics_not_supported",
        ),
        (
            _RUNNER_VECTOR_ROUTE_KIND,
            "compile_target",
            "vector_instruction_route_not_supported",
        ),
        (
            _RUNNER_SHARED_MEMORY_ROUTE_KIND,
            "compile_target",
            "software_managed_shared_memory_route_not_supported",
        ),
    )
    registrations = _RunnerCapabilityRegistration[
        _runner_capability_registration(
            provider_route,
            nothing,
            kind,
            classification,
            reason,
        ) for (kind, classification, reason) in provider_rows
    ]
    for dtype in _RUNNER_CAPABILITY_DTYPES
        for (kind, reason) in
            zip(_RUNNER_DTYPE_PREDICATE_KINDS, _RUNNER_DTYPE_FALSE_REASONS)
            push!(
                registrations,
                _runner_capability_registration(
                    provider_route,
                    dtype,
                    kind,
                    "runtime_query",
                    reason,
                ),
            )
        end
    end
    sort!(registrations; by = registration -> registration.predicate_id)
    return Tuple(registrations)
end

"""Reactant has its own runtime battery; no CPU BLAS compile-target claims are inherited."""
function _runner_reactant_capability_registrations(provider_route::String)
    registrations = collect(_runner_capability_registrations(provider_route))
    push!(
        registrations,
        _runner_capability_registration(
            provider_route,
            nothing,
            _RUNNER_TARGET_IDENTITY_KIND,
            "runtime_query",
            _RUNNER_TARGET_NOT_OBSERVED_REASON,
        ),
    )
    # Constant false route predicates are compile/source declarations of no claim,
    # not runtime observations of hardware absence. Library evidence is shape-limited.
    rows = [
        _runner_capability_registration(
            row.provider_route_id,
            row.dtype,
            row.predicate_kind,
            row.predicate_kind in (
                "library_accelerated",
                "native_matrix_core_on_this_device",
                _RUNNER_VECTOR_ROUTE_KIND,
                _RUNNER_SHARED_MEMORY_ROUTE_KIND,
            ) ? "compile_target" : "runtime_query",
            row.predicate_kind == "native_matrix_core_on_this_device" ?
            "native_matrix_route_not_claimed_use_not_observed" :
            row.predicate_kind in
            (_RUNNER_VECTOR_ROUTE_KIND, _RUNNER_SHARED_MEMORY_ROUTE_KIND) ?
            "$(row.predicate_kind)_not_claimed_use_not_observed" :
            row.predicate_kind == "library_accelerated" ?
            "library_acceleration_not_claimed_by_shape_limited_8x8_probe" :
            row.unsupported_reason_code,
        ) for row in registrations
    ]
    sort!(rows; by = row -> row.predicate_id)
    return Tuple(rows)
end

"""BLAS selection is truthful; unexecuted acceleration predicates are no claims, not absence."""
function _runner_blas_capability_registrations(provider_route::String)
    return Tuple(
        _runner_capability_registration(
            row.provider_route_id,
            row.dtype,
            row.predicate_kind,
            row.predicate_kind in (_RUNNER_ENVIRONMENT_MATH_KIND, "type_present") ?
            "runtime_query" : "compile_target",
            row.predicate_kind in (_RUNNER_ENVIRONMENT_MATH_KIND, "type_present") ?
            row.unsupported_reason_code :
            "$(row.predicate_kind)_not_claimed_use_not_observed",
        ) for row in _runner_capability_registrations(provider_route)
    )
end

function _runner_capability_target_value(value, device_route::Bool)
    if value === nothing
        device_route || throw(
            RunnerError(
                :invalid_request,
                "the host route's target identity is always observed",
            ),
        )
        return nothing
    end
    value isa AbstractString &&
    !isempty(strip(value)) &&
    !occursin('\0', value) &&
    !any(isspace, value) || throw(
        RunnerError(:invalid_request, "capability target value must be one observed token"),
    )
    return String(value)
end

function RunnerCapabilityAuthority(
    execution::ExecutionConfiguration;
    target_identity_scheme,
    target_identity_value,
    producer_identity_sha256,
    producer_argv,
)
    producer =
        producer_identity_sha256 === nothing ? nothing :
        _runner_sha256(producer_identity_sha256, "capability producer identity")
    arguments = Tuple(producer_argv)
    _require_runner_capability_producer_arguments(arguments)
    scheme = _runner_capability_route_scheme(execution)
    target_identity_scheme isa AbstractString && target_identity_scheme == scheme || throw(
        RunnerError(
            :invalid_request,
            "capability target scheme is not the route's registered scheme",
        ),
    )
    device_route = scheme == _RUNNER_DEVICE_TARGET_SCHEME
    value = _runner_capability_target_value(
        target_identity_value,
        device_route || execution.backend_id == "reactant_xla",
    )
    producer === nothing &&
        value !== nothing &&
        throw(
            RunnerError(
                :invalid_request,
                "an observed capability target requires its producer identity",
            ),
        )
    route = _runner_provider_route(execution)
    return RunnerCapabilityAuthority(
        execution,
        route,
        _runner_execution_capability_registrations(execution, route),
        scheme,
        value === nothing ? nothing : (scheme = scheme, value = value),
        producer,
        Tuple(String(argument) for argument in arguments),
        _RUNNER_CAPABILITY_AUTHORITY_TOKEN,
    )
end

function _runner_execution_capability_registrations(execution, route)
    execution.backend_id == "reactant_xla" &&
        return _runner_reactant_capability_registrations(route)
    execution.backend_id == "cpu_blas" &&
        return _runner_blas_capability_registrations(route)
    throw(
        RunnerError(
            :invalid_request,
            "capability route has no registered capability predicates",
        ),
    )
end

function _runner_require_registration(
    authority::RunnerCapabilityAuthority,
    predicate_id::String,
)
    for registration in authority.registrations
        registration.predicate_id == predicate_id && return registration
    end
    throw(
        RunnerError(
            :invalid_result,
            "capability predicate identity is not registered for this runner route",
        ),
    )
end

function _runner_require_registration(
    authority::RunnerCapabilityAuthority,
    dtype::Union{Nothing,String},
    kind::String,
)
    for registration in authority.registrations
        registration.dtype == dtype &&
            registration.predicate_kind == kind &&
            return registration
    end
    throw(
        RunnerError(
            :invalid_result,
            "required capability predicate registration is absent",
        ),
    )
end

function _runner_has_registration(authority::RunnerCapabilityAuthority, kind::String)
    return any(
        registration ->
            registration.dtype === nothing && registration.predicate_kind == kind,
        authority.registrations,
    )
end
