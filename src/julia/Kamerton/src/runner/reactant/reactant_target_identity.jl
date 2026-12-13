const _REACTANT_CPU_RUNTIME_SONAME_PATTERN = r"^libReactantExtra\.so(?:\.[0-9]+)*$"

"""Validate an absolute normalized path to an existing regular Reactant CPU runtime library."""
function _reactant_valid_runtime_library_path(path)
    return path isa String &&
           !occursin('\0', path) &&
           isabspath(path) &&
           !any(part -> part in (".", ".."), splitpath(path)) &&
           occursin(_REACTANT_CPU_RUNTIME_SONAME_PATTERN, basename(path)) &&
           !islink(path) &&
           isfile(path)
end

"""Bind an already observed local CPU allocation to this process's host identity and loaded library."""
function _reactant_cpu_target_join(
    local_hardware_id,
    expected_target::String,
    host_identity,
    runtime_path::String,
)
    local_hardware_id isa Integer &&
    !(local_hardware_id isa Bool) &&
    0 <= local_hardware_id <= typemax(Cint) &&
    expected_target == "cpu" &&
    _reactant_valid_runtime_library_path(runtime_path) ||
        throw(CapabilityRefused("target_identity_not_observed"))
    identity = host_identity()
    return (;
        scheme = identity.scheme,
        value = identity.value,
        pjrt_local_hardware_id = Int(local_hardware_id),
        runtime_path,
    )
end

"""Authenticate a same-process HIP observation; no logical-ID or visibility remapping."""
function _reactant_hip_target_join(local_hardware_id, expected_target::String, query)
    local_hardware_id isa Integer &&
    !(local_hardware_id isa Bool) &&
    0 <= local_hardware_id <= typemax(Cint) &&
    !isempty(expected_target) || throw(CapabilityRefused("target_identity_not_observed"))
    ordinal = Cint(local_hardware_id)
    observation = query(ordinal)
    observation.status == 0 &&
    observation.queried_ordinal == ordinal &&
    !isempty(observation.target_value) &&
    observation.target_value == expected_target ||
        throw(CapabilityRefused("target_identity_not_observed"))
    return (;
        scheme = "hip_gcn_arch_name",
        value = observation.target_value,
        pjrt_local_hardware_id = Int(local_hardware_id),
        hip_device_ordinal = Int(observation.queried_ordinal),
        runtime_version = observation.runtime_version,
        runtime_path = observation.runtime_path,
    )
end
