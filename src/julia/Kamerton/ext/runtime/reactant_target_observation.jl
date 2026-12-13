function _reactant_authenticated_hip_runtime_path(target, path, expected_runtime::String)
    target_end, path_end = findfirst(iszero, target), findfirst(iszero, path)
    target_end !== nothing && path_end !== nothing ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    runtime_path = String(path[1:((path_end::Int)-1)])
    _reactant_runtime_path_matches(runtime_path, expected_runtime) ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    return target_end, runtime_path
end

const _REACTANT_HIP_TARGET_LIBRARY = normpath(
    joinpath(
        @__DIR__,
        "../../../../../build/reactant-hip-target/libkamerton_reactant_hip_target.so",
    ),
)

function _reactant_loaded_build_artifacts(loaded_artifact, failure)
    Base.pkgversion(Reactant) == v"0.2.312" &&
    Base.pkgversion(Reactant.Reactant_jll) == v"0.0.451+0" || throw(
        failure(:snapshot_binding_failed, "the executing Reactant runtime version differs"),
    )
    backend = String(Reactant.XLA.platform_name(Reactant.XLA.default_backend()))
    backend == "cpu" && return ()
    backend == "rocm" || throw(
        failure(:snapshot_binding_failed, "the executing Reactant backend is unsupported"),
    )
    # This is the actual loader inventory, not file existence or a configured path
    # standing in for a loaded binary. Third-party images remain lock/toolchain facts.
    return (
        loaded_artifact(
            "build/reactant-hip-target/libkamerton_reactant_hip_target.so",
            Reactant.Libdl.dllist(),
        ),
    )
end

"""Bind an allocation to the already physically observed selected device."""
function _require_reactant_observed_device(
    allocation::Reactant.ConcreteRArray,
    client,
    hardware_ordinal::Int,
)
    device = Reactant.XLA.device(allocation)
    Reactant.XLA.client(allocation) == client &&
    device !== nothing &&
    Reactant.XLA.is_addressable(device) &&
    Reactant.XLA.client(device) == client &&
    Reactant.XLA.get_local_hardware_id(device) == hardware_ordinal ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    _reactant_optimizer_private_layout(allocation).donated &&
        throw(Kamerton.CapabilityRefused("reactant_device_optimizer_storage_donated"))
    return nothing
end

function _reactant_hip_target_query(ordinal::Cint)
    deployment = _reactant_rocm_deployment()
    isfile(_REACTANT_HIP_TARGET_LIBRARY) ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    queried, version = Ref{Cint}(-1), Ref{Cint}(0)
    target, path = zeros(UInt8, 256), zeros(UInt8, 4096)
    runtime_owner = Reactant.Reactant_jll
    Base.pkgversion(runtime_owner) == v"0.0.451+0" ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    runtime_handle = runtime_owner.libReactantExtra_handle
    runtime_handle != C_NULL ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    status = try
        GC.@preserve runtime_owner begin
            ccall(
                (:kamerton_reactant_hip_target, _REACTANT_HIP_TARGET_LIBRARY),
                Cint,
                (
                    Ptr{Cvoid},
                    Cint,
                    Ref{Cint},
                    Ref{Cint},
                    Ptr{UInt8},
                    Csize_t,
                    Ptr{UInt8},
                    Csize_t,
                ),
                runtime_handle,
                ordinal,
                queried,
                version,
                target,
                length(target),
                path,
                length(path),
            )
        end
    catch error
        error isa ErrorException && (
            startswith(error.msg, "could not load library") ||
            startswith(error.msg, "could not load symbol")
        ) || rethrow()
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    end
    status == 0 || throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    expected_runtime = _reactant_rocm_library(deployment.root, "libamdhip64.so.7")
    target_end, runtime_path =
        _reactant_authenticated_hip_runtime_path(target, path, expected_runtime)
    return (;
        status,
        queried_ordinal = queried[],
        runtime_version = version[],
        target_value = String(target[1:((target_end::Int)-1)]),
        runtime_path,
    )
end

"""Observe the loaded CPU Reactant native shared library through its active handle and live mapping."""
function _reactant_cpu_runtime_library_path(
    loaded_paths = Reactant.Libdl.dllist(),
    declared_path = Reactant.Reactant_jll.libReactantExtra,
    runtime_handle = Reactant.Reactant_jll.libReactantExtra_handle,
    handle_path = Reactant.Libdl.dlpath,
    runtime_version = Base.pkgversion(Reactant.Reactant_jll),
)
    return _reactant_cpu_runtime_library_observation(;
        loaded_paths,
        declared_path,
        runtime_handle,
        handle_path,
        runtime_version,
        compute_sha256 = false,
    ).runtime_path
end

"""Observe the actual executed allocation's device, never the first/default device by assumption."""
function _reactant_executed_target_observation(
    allocation::Reactant.ConcreteRArray,
    expected_client,
    expected_target::String,
    cpu_target_join;
    compute_cpu_sha256::Bool = false,
)
    Base.pkgversion(Reactant) == v"0.2.312" ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    client = Reactant.XLA.client(allocation)
    client == expected_client ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    device = Reactant.XLA.device(allocation)
    device !== nothing &&
    Reactant.XLA.is_addressable(device) &&
    Reactant.XLA.client(device) == client ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    backend = String(Reactant.XLA.platform_name(client))
    ordinal = Reactant.XLA.get_local_hardware_id(device::Reactant.XLA.PJRT.Device)
    if backend == "cpu"
        # Only the CPU route supplies a join; any other route's CPU allocation is refused.
        cpu_target_join === nothing &&
            throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
        observed =
            _reactant_cpu_runtime_library_observation(; compute_sha256 = compute_cpu_sha256)
        joined = cpu_target_join(ordinal, expected_target, observed.runtime_path)
        return compute_cpu_sha256 ?
               merge(joined, (; runtime_sha256 = observed.runtime_sha256::String)) : joined
    end
    backend == "rocm" || throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    observation =
        _reactant_hip_target_join(ordinal, expected_target, _reactant_hip_target_query)
    _reactant_configure_autotune_cache!(observation)
    return observation
end

const _REACTANT_AUTOTUNE_CACHE_BASE = Ref{Union{Nothing,String}}(nothing)
const _REACTANT_AUTOTUNE_COMPILER_SHA256 = Ref{Union{Nothing,String}}(nothing)
const _REACTANT_AUTOTUNE_CACHE_OBSERVATION = Ref{Any}(nothing)
const _REACTANT_AUTOTUNE_ROUTE = Ref{Any}(nothing)

# contract: ROCm tunes at level 3 (XLA's own safety check off, tuning on);
# another level changes every tuned ROCm compilation and its authenticated cache partition.
const _REACTANT_ROCM_TUNED_AUTOTUNE_LEVEL = 3

# contract: LLVM clang-offload-bundler uncompressed layout: a 24-byte magic, a little-endian
# UInt64 entry count, then per entry UInt64 offset, size and identifier length plus the
# identifier. Any other layout (for example a compressed bundle) is unreadable, which keeps
# the ordinary tuning guard.
const _OFFLOAD_BUNDLE_MAGIC = Vector{UInt8}(codeunits("__CLANG_OFFLOAD_BUNDLE__"))
const _OFFLOAD_BUNDLE_DEVICE_PREFIXES =
    ("hipv4-amdgcn-amd-amdhsa--", "hip-amdgcn-amd-amdhsa--")
# derived: bounds that stop a corrupt header from driving unbounded reads; the pinned
# library has six entries per bundle and identifiers under forty bytes.
const _OFFLOAD_BUNDLE_ENTRY_LIMIT = 256
const _OFFLOAD_BUNDLE_IDENTIFIER_LIMIT = 256

"""Read one ELF64 section header: name offset, file offset, size and alignment."""
function _elf64_section_header(stream::IO, table_offset::UInt64, entry_size::UInt16, index)
    seek(stream, table_offset + UInt64(entry_size) * UInt64(index))
    name_offset = ltoh(read(stream, UInt32))
    skip(stream, 20) # sh_type, sh_flags and sh_addr precede sh_offset.
    offset = ltoh(read(stream, UInt64))
    size = ltoh(read(stream, UInt64))
    skip(stream, 8) # sh_link and sh_info precede sh_addralign.
    alignment = ltoh(read(stream, UInt64))
    return (; name_offset, offset, size, alignment)
end

"""Locate one named section of a little-endian ELF64 image through its section table."""
function _elf64_section(stream::IO, wanted::String)
    seekstart(stream)
    identification = read(stream, 16)
    # contract: the ELF64 gABI fixes every header offset read here. Bytes 0-3 are the ELF
    # magic, byte 4 ELFCLASS64 (2) and byte 5 ELFDATA2LSB (1).
    length(identification) == 16 &&
    identification[1:6] == UInt8[0x7f, 0x45, 0x4c, 0x46, 0x02, 0x01] ||
        throw(ArgumentError("prebuilt library is not a little-endian ELF64 image"))
    seek(stream, 0x28) # e_shoff in the ELF64 file header.
    table_offset = ltoh(read(stream, UInt64))
    seek(stream, 0x3a) # e_shentsize, e_shnum and e_shstrndx.
    entry_size = ltoh(read(stream, UInt16))
    entry_count = ltoh(read(stream, UInt16))
    names_index = ltoh(read(stream, UInt16))
    entry_size >= 0x40 && names_index < entry_count ||
        throw(ArgumentError("prebuilt library section table is malformed"))
    names = _elf64_section_header(stream, table_offset, entry_size, names_index)
    for index = 0:(Int(entry_count)-1)
        header = _elf64_section_header(stream, table_offset, entry_size, index)
        seek(stream, names.offset + header.name_offset)
        String(readuntil(stream, 0x00)) == wanted && return header
    end
    throw(ArgumentError("prebuilt library has no $wanted section"))
end

"""The device processor an offload entry carries, or nothing for the host entry."""
function _offload_bundle_processor(identifier::String)
    startswith(identifier, "host-") && return nothing
    matched =
        findfirst(prefix -> startswith(identifier, prefix), _OFFLOAD_BUNDLE_DEVICE_PREFIXES)
    matched === nothing &&
        throw(ArgumentError("offload bundle names an unknown target kind"))
    prefix = _OFFLOAD_BUNDLE_DEVICE_PREFIXES[matched]
    processor = first(split(chopprefix(identifier, prefix), ':'))
    isempty(processor) && throw(ArgumentError("offload bundle names an empty processor"))
    return String(processor)
end

"""Read one bundle header: its device processors and the bytes it occupies."""
function _offload_bundle_entries(stream::IO, start::UInt64)
    seek(stream, start)
    read(stream, length(_OFFLOAD_BUNDLE_MAGIC)) == _OFFLOAD_BUNDLE_MAGIC ||
        throw(ArgumentError("prebuilt library holds an unreadable offload bundle"))
    entry_count = ltoh(read(stream, UInt64))
    0 < entry_count <= _OFFLOAD_BUNDLE_ENTRY_LIMIT ||
        throw(ArgumentError("offload bundle entry count is invalid"))
    extent, processors = UInt64(0), String[]
    for _ = 1:entry_count
        entry_offset = ltoh(read(stream, UInt64))
        entry_size = ltoh(read(stream, UInt64))
        identifier_length = ltoh(read(stream, UInt64))
        identifier_length <= _OFFLOAD_BUNDLE_IDENTIFIER_LIMIT ||
            throw(ArgumentError("offload bundle identifier is too long"))
        identifier = read(stream, identifier_length)
        length(identifier) == identifier_length ||
            throw(ArgumentError("offload bundle identifier is truncated"))
        extent = max(extent, Base.checked_add(entry_offset, entry_size))
        processor = _offload_bundle_processor(String(identifier))
        processor === nothing || push!(processors, processor)
    end
    return processors, max(extent, UInt64(position(stream)) - start)
end

"""Inventory the device processors of every HIP offload bundle in the prebuilt library."""
function _reactant_library_code_objects(path::AbstractString)
    return open(path, "r") do stream
        section = _elf64_section(stream, ".hip_fatbin")
        alignment = max(section.alignment, UInt64(1))
        finish = Base.checked_add(section.offset, section.size)
        cursor, bundle_count, processors = section.offset, 0, Set{String}()
        while cursor < finish
            names, extent = _offload_bundle_entries(stream, cursor)
            Base.checked_add(cursor, extent) <= finish ||
                throw(ArgumentError("offload bundle exceeds its section"))
            union!(processors, names)
            bundle_count += 1
            # Bundles start at the section's alignment; the last one is not padded, so the
            # next aligned start may lie past the section end.
            occupied = cld(cursor - section.offset + extent, alignment) * alignment
            cursor = section.offset + occupied
        end
        (; path = String(path), bundle_count, processors = sort!(collect(processors)))
    end
end

"""Resolve once per process from executed device queries and the loaded library's code."""
function _reactant_rocm_autotune_route()
    route = _REACTANT_AUTOTUNE_ROUTE[]
    route === nothing || return route
    devices = Reactant.addressable_devices()
    ordinals = [Cint(Reactant.XLA.get_local_hardware_id(device)) for device in devices]
    targets = map(ordinals) do ordinal
        _reactant_hip_target_query(ordinal).target_value
    end
    inventory = try
        _reactant_library_code_objects(Reactant.Reactant_jll.libReactantExtra)
    catch error
        error isa Union{ArgumentError,EOFError,SystemError,OverflowError} || rethrow()
        @info "Reactant library code objects unreadable; tuning stays required" reason =
            sprint(showerror, error)
        nothing
    end
    route =
        _reactant_autotune_route(targets, inventory, _REACTANT_ROCM_TUNED_AUTOTUNE_LEVEL)
    _REACTANT_AUTOTUNE_ROUTE[] = route
    return route
end

"""Producer toolchain rows naming this ROCm process's XLA autotune level and why."""
function _reactant_autotune_toolchain(route = _reactant_rocm_autotune_route())
    return (
        ("xla_gpu_autotune_level", string(route.level)),
        ("xla_gpu_autotune_reason", route.reason),
    )
end

"""Apply the approved ROCm tuning level and the existing cache phase per compilation."""
function _reactant_autotune_debug_options()
    policy = _reactant_autotune_policy()
    modes = Reactant.Proto.xla.var"DebugOptions.AutotuneCacheMode"
    mode = policy.update ? modes.AUTOTUNE_CACHE_MODE_UPDATE : modes.AUTOTUNE_CACHE_MODE_READ
    options = (;
        xla_gpu_experimental_autotune_cache_mode = mode,
        xla_gpu_require_complete_aot_autotune_results = policy.require_complete,
    )
    backend = String(Reactant.XLA.platform_name(Reactant.XLA.default_backend()))
    backend == "rocm" || return options
    # Supported ROCm chips tune at level 3; chips absent from the prebuilt library's code
    # objects run at level 0, where tuning writes no cache entries so replay cannot require hits.
    level = _reactant_rocm_autotune_route().level
    return merge(
        options,
        (;
            xla_gpu_require_complete_aot_autotune_results = policy.require_complete &&
                                                            level > 0,
            xla_gpu_autotune_level = level,
        ),
    )
end

"""Carry the existing per-call synchronization and complete autotune policy together."""
function _reactant_autotune_compile_options(; synchronous::Bool)
    return Reactant.CompileOptions(;
        sync = synchronous,
        donated_args = :none,
        xla_debug_options = _reactant_autotune_debug_options(),
    )
end

"""Query UUID and HIP API version through the already joined runtime, not a global loader."""
function _reactant_autotune_device_identity(ordinal::Int)
    version = Ref{Cint}(0)
    uuid = zeros(UInt8, 16) # HIP hipUUID ABI: sixteen raw bytes, rendered as hexadecimal.
    owner = Reactant.Reactant_jll
    status = try
        GC.@preserve owner begin
            ccall(
                (:kamerton_reactant_hip_autotune_identity, _REACTANT_HIP_TARGET_LIBRARY),
                Cint,
                (Ptr{Cvoid}, Cint, Ref{Cint}, Ptr{UInt8}, Csize_t),
                owner.libReactantExtra_handle,
                Cint(ordinal),
                version,
                uuid,
                length(uuid),
            )
        end
    catch error
        error isa ErrorException && (
            startswith(error.msg, "could not load library") ||
            startswith(error.msg, "could not load symbol")
        ) || rethrow()
        throw(ArgumentError("autotune device identity API is unavailable"))
    end
    status == 0 && version[] > 0 && any(!iszero, uuid) ||
        throw(ArgumentError("autotune device identity query failed"))
    return (; device_uuid = bytes2hex(uuid), hip_driver_version = string(version[]))
end

function _reactant_autotune_context(observation, options)
    device = _reactant_autotune_device_identity(observation.hip_device_ordinal)
    note = read("/sys/module/amdgpu/notes/.note.gnu.build-id")
    !isempty(note) || throw(ArgumentError("loaded amdgpu build note is empty"))
    compiler = _REACTANT_AUTOTUNE_COMPILER_SHA256[]
    if compiler === nothing
        compiler = bytes2hex(open(sha256, Reactant.Reactant_jll.libReactantExtra))
        _REACTANT_AUTOTUNE_COMPILER_SHA256[] = compiler
    end
    return (;
        device_uuid = device.device_uuid,
        target_value = observation.value,
        hip_driver_version = device.hip_driver_version,
        kernel_release = String(strip(read("/proc/sys/kernel/osrelease", String))),
        kernel_version = String(strip(read("/proc/sys/kernel/version", String))),
        amdgpu_build_note_sha256 = bytes2hex(sha256(note)),
        runtime_sha256 = bytes2hex(open(sha256, observation.runtime_path)),
        compiler_sha256 = compiler,
        reactant_version = string(Base.pkgversion(Reactant)),
        reactant_jll_version = string(Base.pkgversion(Reactant.Reactant_jll)),
        julia_version = string(VERSION),
        autotune_level = string(options.xla_gpu_autotune_level),
    )
end

"""Keep tuning enabled even when a host cannot authenticate or save its choices."""
function _reactant_configure_autotune_cache!(
    observation;
    options = nothing,
    cache = Reactant.PersistentCompileCache,
    context_builder = _reactant_autotune_context,
)
    core = Kamerton
    try
        # Vendor cache-path lookup may touch storage; retain the existing persistence failure policy.
        effective =
            options === nothing ?
            Reactant.XLA.get_debug_options(; _reactant_autotune_debug_options()...) :
            options
        route = _reactant_rocm_autotune_route()
        # Level 0 is admitted only for this executed device's chip, never for the route.
        _require_reactant_autotuning(
            effective.xla_gpu_autotune_level,
            effective.xla_gpu_deterministic_ops,
            observation.value,
            route.inventory,
        )
        if _REACTANT_AUTOTUNE_CACHE_BASE[] === nothing
            base = _reactant_autotune_store()
            _REACTANT_AUTOTUNE_CACHE_BASE[] = base
        end
        context = context_builder(observation, effective)
        selected = _reactant_autotune_cache_directory(
            _REACTANT_AUTOTUNE_CACHE_BASE[]::String,
            context,
        )
        inputs = _reactant_autotune_cache_inputs(selected.directory)
        record = Dict{String,Any}(
            "status" => "configured",
            "context_identity" => selected.identity,
            "context" => Dict(string(key) => value for (key, value) in pairs(context)),
            "available_cache_entries" => inputs,
            "autotune_reason" => route.reason,
            "repeatability" => "not_assessed",
        )
        cache.CACHE_DIR[] = selected.directory
        cache.AUTOTUNE_CACHE_ENABLED[] = true
        _REACTANT_AUTOTUNE_CACHE_OBSERVATION[] = record
        @info "Reactant autotune cache inputs" record = String(core._canonical_json(record))
    catch error
        error isa Union{ArgumentError,SystemError,Base.IOError} || rethrow()
        policy = _reactant_autotune_policy()
        policy.require_complete && rethrow()
        cache.AUTOTUNE_CACHE_ENABLED[] = false
        record = Dict{String,Any}(
            "status" => "not_saved",
            "reason" => sprint(showerror, error),
            "repeatability" => "not_assessed",
        )
        _REACTANT_AUTOTUNE_CACHE_OBSERVATION[] = record
        @info "Reactant autotuning stays enabled without persistent choices" record =
            String(core._canonical_json(record))
    end
    return nothing
end
