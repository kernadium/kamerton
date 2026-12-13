"""A Reactant runtime route observed in an isolated probe process."""
struct ReactantRuntimeObservation
    requested_backend_id::String
    observed_backend_id::String
    reactant_version::VersionNumber
    addressable_device_count::UInt64
end

# The pinned XLA CPU runtime's FTZ/DAZ cannot retain the required q8
# subnormal-only block: scale word0 rather than1, code257=127 rather than255.
# CPU runtime codec readback binds this route predicate
# in the prospective registration packet. It is not an input-dependent refusal.
const _REACTANT_CPU_Q8_REFUSAL = "reactant_cpu_blockwise_q8_storage_unavailable_xla_ftz_daz"

"""Reject a CPU model that needs quantized state before acquiring its PJRT client."""
function _require_reactant_model_storage(configuration)
    optimizer = configuration.optimizer_configuration
    optimizer === nothing && return nothing
    Kamerton._julia_reactant_backend_id(configuration.execution_configuration) == "cpu" &&
        Kamerton._uses_blockwise_q8(
            optimizer.optimizer_variant,
            configuration.model_configuration,
        ) &&
        throw(CapabilityRefused(_REACTANT_CPU_Q8_REFUSAL))
    return nothing
end

# This policy belongs only to the isolated Reactant observation child. In particular, the
# ROCm preload must never reach package setup/precompilation or the CPU BLAS route.
const _REACTANT_ROCM_LIBRARY_NAMES =
    ("libhsa-runtime64.so.1", "libamdhip64.so.7", "libhipblaslt.so.1", "librocblas.so.5")

"""Select one SDK only when a ROCm child needs it, never from unrelated ambient settings."""
function _reactant_rocm_root(environment)
    supplied = filter(name -> lowercase(name) == "rocm_path", collect(keys(environment)))
    isempty(supplied) ||
        supplied == ["ROCM_PATH"] ||
        throw(CapabilityRefused("reactant_rocm_deployment_override_invalid"))
    requested = get(environment, "ROCM_PATH", "/opt/rocm")
    isabspath(requested) &&
    !any(character -> isspace(character) || character in ('\0', ':', ';'), requested) ||
        throw(CapabilityRefused("reactant_rocm_deployment_override_invalid"))
    root = try
        realpath(requested)
    catch error
        error isa Base.IOError || rethrow()
        throw(CapabilityRefused("reactant_rocm_deployment_unavailable"))
    end
    isdir(root) &&
    !any(character -> isspace(character) || character in ('\0', ':', ';'), root) ||
        throw(CapabilityRefused("reactant_rocm_deployment_override_invalid"))
    return root
end

"""Allow normal SONAME links only when their actual regular files stay inside this SDK."""
function _reactant_rocm_library(root::String, name::String)
    name in _REACTANT_ROCM_LIBRARY_NAMES ||
        throw(ArgumentError("unknown Reactant ROCm library role"))
    path = joinpath(root, "lib", name)
    resolved, resolved_root = try
        realpath(path), realpath(root)
    catch error
        error isa Base.IOError || rethrow()
        throw(CapabilityRefused("reactant_rocm_library_unavailable"))
    end
    resolved_root == root &&
    isfile(resolved) &&
    first(splitpath(relpath(resolved, root))) != ".." ||
        throw(CapabilityRefused("reactant_rocm_library_outside_deployment"))
    return path
end

"""Pair the exact ordered preload and HIP role with one selected canonical deployment."""
function _reactant_rocm_deployment(environment = ENV)
    root = _reactant_rocm_root(environment)
    libraries =
        map(name -> _reactant_rocm_library(root, name), _REACTANT_ROCM_LIBRARY_NAMES)
    return (; root, preload = join(libraries, ':'), hip_runtime = libraries[2])
end

"""Compare an observed runtime path to its selected SONAME without rewriting the wire path."""
function _reactant_runtime_path_matches(observed, expected::String)
    observed isa String && isabspath(observed) && isfile(observed) && isfile(expected) ||
        return false
    return try
        realpath(observed) == realpath(expected)
    catch error
        error isa Base.IOError || rethrow()
        false
    end
end
# Native compiler defaults keep autotuning enabled; cache choices are bound after device observation.
const _REACTANT_ROCM_XLA_FLAGS = ""

function _parse_reactant_launcher_allocator_default(
    text::AbstractString,
    name::String,
    path::AbstractString,
)
    matched = match(Regex(raw": \"\$\{" * name * raw":=([^}]+)\}\""), text)
    captured = matched === nothing ? nothing : matched.captures[1]
    captured === nothing && error("missing $(name) default in $(path)")
    return String(captured)
end

function _reactant_launcher_allocator_default(name::String)
    path = normpath(joinpath(@__DIR__, "..", "bin", "kamerton-engine-julia.in"))
    include_dependency(path)
    return _parse_reactant_launcher_allocator_default(read(path, String), name, path)
end

const _REACTANT_DEFAULT_GPU_PREALLOCATE =
    _reactant_launcher_allocator_default("XLA_REACTANT_GPU_PREALLOCATE")
const _REACTANT_DEFAULT_GPU_MEM_FRACTION =
    _reactant_launcher_allocator_default("XLA_REACTANT_GPU_MEM_FRACTION")

"""Default Reactant GPU allocator settings on a mutable environment map only when unset."""
function _apply_default_reactant_gpu_allocator_environment!(environment)
    get!(environment, "XLA_REACTANT_GPU_PREALLOCATE", _REACTANT_DEFAULT_GPU_PREALLOCATE)
    get!(environment, "XLA_REACTANT_GPU_MEM_FRACTION", _REACTANT_DEFAULT_GPU_MEM_FRACTION)
    return environment
end

"""Check the settings cached at Reactant import, before selecting/creating a client."""
function _require_reactant_gpu_allocator_configuration(
    environment,
    cached_preallocate,
    cached_mem_fraction,
)
    configured = get(environment, "XLA_REACTANT_GPU_PREALLOCATE", nothing)
    configured in ("true", "false") || throw(
        CapabilityRefused("reactant_gpu_allocator_configuration_required_before_import"),
    )
    (configured == "true") == cached_preallocate || throw(
        CapabilityRefused("reactant_gpu_allocator_configuration_changed_after_import"),
    )
    fraction_text = get(environment, "XLA_REACTANT_GPU_MEM_FRACTION", nothing)
    fraction = fraction_text isa AbstractString ? tryparse(Float64, fraction_text) : nothing
    fraction !== nothing && isfinite(fraction) && 0.0 <= fraction <= 1.0 || throw(
        CapabilityRefused("reactant_gpu_allocator_configuration_required_before_import"),
    )
    Float64(cached_mem_fraction) == fraction || throw(
        CapabilityRefused("reactant_gpu_allocator_configuration_changed_after_import"),
    )
    return nothing
end

function _require_reactant_environment_value(environment, name::String, expected::String)
    inherited = get(environment, name, "")
    isempty(inherited) ||
        inherited == expected ||
        throw(CapabilityRefused("reactant_runtime_environment_conflict: " * name))
    return nothing
end

"""Construct, but never execute, the existing probe with its declared runtime closure."""
function _reactant_probe_command(
    script::String,
    requested_backend_id::String;
    julia_command::Cmd = Base.julia_cmd(),
    inherited_environment = ENV,
)
    backend = _reactant_backend_id(requested_backend_id)
    deployment =
        backend == "rocm" ? _reactant_rocm_deployment(inherited_environment) : nothing
    preload = deployment === nothing ? "" : deployment.preload
    flags = backend == "rocm" ? _REACTANT_ROCM_XLA_FLAGS : ""
    for (name, expected) in (
        ("LD_PRELOAD", preload),
        ("XLA_FLAGS", flags),
        ("LD_LIBRARY_PATH", ""),
        ("HSA_OVERRIDE_GFX_VERSION", ""),
    )
        _require_reactant_environment_value(inherited_environment, name, expected)
    end
    child_environment = Dict{String,String}(inherited_environment)
    deployment === nothing || (child_environment["ROCM_PATH"] = deployment.root)
    child_environment["LD_PRELOAD"] = preload
    child_environment["XLA_FLAGS"] = flags
    _apply_default_reactant_gpu_allocator_environment!(child_environment)
    child_environment["JULIA_LOAD_PATH"] = "@:@stdlib"
    if backend == "cpu"
        for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
            _require_reactant_environment_value(inherited_environment, name, "")
            child_environment[name] = ""
        end
    end
    project = normpath(joinpath(@__DIR__, "..", "environments", "reactant"))
    script = "import Logging, StyledStrings; " * script
    command = `$julia_command --startup-file=no --history-file=no --compiled-modules=existing \
        --project=$project -e $script $backend`
    if isdefined(Main, :KAMERTON_REACTANT_DEPRECATION_GUARD)
        guard = normpath(joinpath(@__DIR__, "..", "reactant_deprecation_guard.jl"))
        Main.KAMERTON_REACTANT_DEPRECATION_GUARD.path == guard ||
            error("Reactant load guard path changed")
        command = `$julia_command --startup-file=no --history-file=no --compiled-modules=no \
            --depwarn=yes -L $guard --project=$project -e $script $backend`
    end
    return setenv(command, child_environment)
end

"""Retain ordinary exits; a signaled native child is an out-of-taxonomy crash, not success."""
_reactant_child_exitcode(process) =
    iszero(process.termsignal) ? process.exitcode : 128 + process.termsignal

function _reactant_backend_id(value)
    value isa AbstractString ||
        throw(ConfigurationError("Reactant backend_id must be a string"))
    backend_id = String(value)
    backend_id in ("cpu", "rocm") ||
        throw(ConfigurationError("Reactant backend_id is outside the closed registry"))
    return backend_id
end

_reactant_extension() =
    Base.get_extension(parentmodule(CapabilityRefused), :KamertonReactantExt)

function _observe_reactant_runtime(requested_backend_id::String, extension)
    extension === nothing && throw(CapabilityRefused("reactant_runtime_unavailable"))
    observed = extension.probe_reactant_runtime(requested_backend_id)
    return ReactantRuntimeObservation(
        observed.requested_backend_id,
        observed.observed_backend_id,
        observed.reactant_version,
        observed.addressable_device_count,
    )
end

"""
Observe one Reactant/XLA backend without silently substituting a runtime.

Reactant is an optional Julia package extension. Its physical runtime probe executes in a child
process because a malformed vendor stack may terminate the process before Julia can throw. A
missing extension, failed child, substituted backend, or empty device set is therefore reported as
`CapabilityRefused` without endangering the caller or claiming a false route. The result is a local
runtime observation, not authenticated conformance evidence or proof of numerical execution.
"""
observe_reactant_runtime(requested_backend_id) = _observe_reactant_runtime(
    _reactant_backend_id(requested_backend_id),
    _reactant_extension(),
)

# XLA may compile untuned (level 0) only on a chip for which the installed
# prebuilt Reactant library carries no device code. The inventory is read from the library's
# own offload bundles, so the exception ends by itself once a release ships code for the chip.
const _REACTANT_UNTUNED_CHIP_REASON = "chip_not_supported_by_reactant_prebuilt_library"
const _REACTANT_TUNED_CHIP_REASON = "chip_supported_by_reactant_prebuilt_library"
const _REACTANT_UNREADABLE_LIBRARY_REASON = "reactant_prebuilt_library_code_objects_unreadable"

"""A generic code object may run on the chip: with no coverage table it counts as code."""
_reactant_code_object_may_run(code_object::String, processor::AbstractString) =
    code_object == processor || endswith(code_object, "-generic")

"""True only when a readable library inventory has no code object for the observed chip."""
function _reactant_library_lacks_target(inventory, target_value)
    inventory isa NamedTuple && target_value isa String || return false
    processor = first(split(target_value, ':')) # HIP may append feature flags.
    return !isempty(processor) &&
           inventory.bundle_count > 0 &&
           !any(Base.Fix2(_reactant_code_object_may_run, processor), inventory.processors)
end

"""A missing cache never disables the autotuner; level 0 needs a chip it cannot tune."""
function _require_reactant_autotuning(
    level,
    deterministic_operations,
    target_value = nothing,
    inventory = nothing,
)
    level isa Integer && !(level isa Bool) && deterministic_operations === false ||
        throw(CapabilityRefused("reactant_autotuning_disabled"))
    level > 0 && return nothing
    level == 0 && _reactant_library_lacks_target(inventory, target_value) && return nothing
    throw(CapabilityRefused("reactant_autotuning_disabled"))
end

"""Resolve one process's ROCm autotune level from its observed chips and library code."""
function _reactant_autotune_route(observed_targets, inventory, tuned_level::Int)
    tuned_level > 0 || throw(ArgumentError("tuned autotune level must be positive"))
    isempty(observed_targets) && throw(CapabilityRefused("target_identity_not_observed"))
    untuned = all(t -> _reactant_library_lacks_target(inventory, t), observed_targets)
    reason =
        untuned ? _REACTANT_UNTUNED_CHIP_REASON :
        inventory isa NamedTuple ? _REACTANT_TUNED_CHIP_REASON :
        _REACTANT_UNREADABLE_LIBRARY_REASON
    return (;
        level = untuned ? 0 : tuned_level,
        reason,
        observed_targets = sort!(unique(String[target for target in observed_targets])),
        inventory,
    )
end

const _REACTANT_AUTOTUNE_REQUIRED_FIELDS = (
    :device_uuid,
    :target_value,
    :hip_driver_version,
    :kernel_release,
    :kernel_version,
    :amdgpu_build_note_sha256,
    :runtime_sha256,
    :compiler_sha256,
    :reactant_version,
    :reactant_jll_version,
    :julia_version,
    :autotune_level,
)

"""Authenticate one actual device/driver/compiler context, independent of run directories."""
function _reactant_autotune_context_bytes(context::NamedTuple)
    keys(context) == _REACTANT_AUTOTUNE_REQUIRED_FIELDS ||
        throw(ArgumentError("autotune context fields differ"))
    all(value -> value isa String && !isempty(value), values(context)) ||
        throw(ArgumentError("autotune context requires observed nonempty values"))
    for field in
        (:device_uuid, :amdgpu_build_note_sha256, :runtime_sha256, :compiler_sha256)
        value = getproperty(context, field)
        extent = field === :device_uuid ? 32 : 64 # HIP UUID bytes or SHA-256 hex encoding.
        length(value) == extent &&
        all(character -> character in "0123456789abcdef", value) ||
            throw(ArgumentError("autotune context identity is invalid"))
        any(!=('0'), value) ||
            throw(ArgumentError("autotune context identity is unobserved"))
    end
    return Kamerton._canonical_json(
        Dict{String,Any}(string(key) => value for (key, value) in pairs(context)),
    )
end

"""Prepare a private owned cache base only after checking its complete ancestry."""
function _prepare_reactant_autotune_cache_base(base::String)
    isabspath(base) || throw(ArgumentError("autotune cache base must be absolute"))
    current = base
    while true
        islink(current) && throw(ArgumentError("autotune cache path contains a symlink"))
        parent = dirname(current)
        parent == current && break
        current = parent
    end
    mkpath(base; mode = 0o700)
    _reactant_autotune_owned_path(base) && (stat(base).mode & 0o077) == 0 ||
        throw(ArgumentError("autotune cache base must be private owned storage"))
    return nothing
end

const _REACTANT_AUTOTUNE_TMP_COUNTER = Threads.Atomic{UInt64}(0)

_reactant_autotune_is_enoent(error) =
    (error isa SystemError && error.errnum == Base.Libc.ENOENT) ||
    (error isa Base.IOError && error.code == Base.UV_ENOENT)

function _publish_reactant_autotune_directory!(
    directory::String,
    metadata::Vector{UInt8};
    staging::Union{Nothing,String} = nothing,
)
    islink(directory) &&
        throw(ArgumentError("autotune cache directory is not owned storage"))
    ispath(directory) && return nothing
    n = Threads.atomic_add!(_REACTANT_AUTOTUNE_TMP_COUNTER, UInt64(1))
    tmp =
        staging === nothing ?
        joinpath(dirname(directory), ".tmp_context_$(getpid())_$(time_ns())_$(n)") : staging
    fs, created, renamed = Base.Filesystem, false, false
    flags = fs.JL_O_CREAT | fs.JL_O_EXCL | fs.JL_O_WRONLY
    try
        mkdir(tmp; mode = 0o700)
        created = true
        io = fs.open(joinpath(tmp, "context.json"), flags, 0o600)
        try
            write(io, metadata)
        finally
            close(io)
        end
        try
            fs.rename(tmp, directory)
            renamed = true
        catch error
            error isa Base.IOError && error.code in (Base.UV_EEXIST, Base.UV_ENOTEMPTY) ||
                rethrow()
        end
    finally
        created && !renamed && rm(tmp; recursive = true, force = true)
    end
end

"""Reuse only a complete matching context; never rewrite or delete a stale cache."""
function _reactant_autotune_cache_directory(base::String, context::NamedTuple)
    _prepare_reactant_autotune_cache_base(base)
    metadata = _reactant_autotune_context_bytes(context)
    identity = bytes2hex(sha256(metadata))
    directory = joinpath(base, "device-contexts", identity)
    parent = dirname(directory)
    islink(parent) && throw(ArgumentError("autotune cache directory is not owned storage"))
    mkpath(parent; mode = 0o700)
    _publish_reactant_autotune_directory!(directory, metadata)
    isdir(directory) && _reactant_autotune_owned_path(directory) ||
        throw(ArgumentError("autotune cache directory is not owned storage"))
    _require_reactant_autotune_context_record(joinpath(directory, "context.json"), metadata)
    return (; directory, identity)
end

function _require_reactant_autotune_context_record(path::String, metadata::Vector{UInt8})
    isfile(path) && _reactant_autotune_owned_path(path) ||
        throw(ArgumentError("autotune cache context is not a regular file"))
    read(path) == metadata ||
        throw(ArgumentError("autotune cache context is missing or differs"))
    return nothing
end

"""Record available cache bytes, not a claim that a particular compilation consumed them."""
function _reactant_autotune_cache_inputs(directory::String)
    path = joinpath(directory, "xla_gpu_per_fusion_autotune_cache_dir")
    islink(path) && throw(ArgumentError("autotune choices are not owned storage"))
    ispath(path) || return Any[]
    isdir(path) && _reactant_autotune_owned_path(path) ||
        throw(ArgumentError("autotune choices are not owned storage"))
    entries = Any[]
    _reactant_autotune_cache_entries!(entries, path, path, 0)
    return sort!(entries; by = entry -> entry["name"])
end

_reactant_autotune_owned_path(path::String) =
    !islink(path) && stat(path).uid == Base.Libc.geteuid()

function _reactant_autotune_visit_entry!(entries, root, entry, depth, uid)
    name, st = basename(entry), lstat(entry)
    islink(st) && throw(ArgumentError("autotune choice entry is not owned storage"))
    (startswith(name, ".tmp_") || st.mode == 0) && return nothing
    st.uid == uid || throw(ArgumentError("autotune choice entry is not owned storage"))
    if isdir(st)
        depth == 0 && name == "tmp" && return nothing # Flat-layout atomic-write scratch.
        depth < 2 || throw(ArgumentError("autotune choice directory is too deep"))
        return _reactant_autotune_cache_entries!(entries, root, entry, depth + 1)
    end
    record = _reactant_autotune_cache_entry(root, entry, depth)
    record === nothing || push!(entries, record)
end

"""Inventory the vendor's flat .textproto files or device[/version]/fingerprint.pb layout."""
function _reactant_autotune_cache_entries!(entries, root, path, depth)
    names = try
        readdir(path; join = true, sort = true)
    catch error
        _reactant_autotune_is_enoent(error) && return nothing
        rethrow()
    end
    uid = Base.Libc.geteuid()
    foreach(e -> _reactant_autotune_visit_entry!(entries, root, e, depth, uid), names)
end

function _reactant_autotune_cache_entry(root::String, path::String, depth::Int)
    name, st = basename(path), lstat(path)
    islink(st) && throw(ArgumentError("autotune choice is not a regular file"))
    (startswith(name, ".tmp_") || st.mode == 0) && return nothing
    isfile(st) || throw(ArgumentError("autotune choice is not a regular file"))
    endswith(name, depth == 0 ? ".textproto" : ".pb") ||
        throw(ArgumentError("autotune choice has an unexpected native layout"))
    raw = try
        read(path)
    catch error
        _reactant_autotune_is_enoent(error) && return nothing
        rethrow()
    end
    return Dict{String,Any}(
        "name" => relpath(path, root),
        "bytes" => length(raw),
        "sha256" => bytes2hex(sha256(raw)),
    )
end

"""Private task-scoped compilation policy; unscoped ordinary work retains UPDATE."""
function _with_reactant_autotune_phase(action, phase::Symbol)
    _reactant_autotune_policy(phase)
    return task_local_storage(action, :kamerton_reactant_autotune_phase, phase)
end

function _reactant_autotune_policy(
    phase = get(
        task_local_storage(),
        :kamerton_reactant_autotune_phase,
        _reactant_launch_autotune_phase(),
    ),
)
    phase in (:tuning, :conformance, :timing) ||
        throw(ArgumentError("unknown Reactant autotune phase"))
    return (; update = phase === :tuning, require_complete = phase !== :tuning)
end

"""Checked and timed launches share replay policy; tuning is an explicit earlier launch."""
function _reactant_launch_autotune_phase(environment = ENV)
    phase = get(environment, "KAMERTON_TUNING_PHASE", "tuning")
    phase in ("tuning", "replay") || throw(ArgumentError("unknown Reactant tuning phase"))
    return phase == "tuning" ? :tuning : :conformance
end

"""One caller-owned store for the harness and both compiler-backed Python/Julia routes."""
function _reactant_autotune_store(environment = ENV)
    store = get(environment, "KAMERTON_TUNING_STORE", "")
    if isempty(store)
        cache = get(environment, "XDG_CACHE_HOME", joinpath(homedir(), ".cache"))
        store = joinpath(cache, "kamerton")
    end
    isabspath(store) || throw(ArgumentError("tuning store must be absolute"))
    return joinpath(store, "reactant-autotune")
end
