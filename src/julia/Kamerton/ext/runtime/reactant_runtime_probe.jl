const _PROBE_RECORD_PREFIX = "KAMERTON_REACTANT_RUNTIME_V1"
const _PROBE_TIMEOUT_SECONDS = 90.0
const _GUARDED_PROBE_TIMEOUT_SECONDS = 900.0
const _PROBE_OUTPUT_BYTE_LIMIT = 4096
const _PROBE_SCRIPT = raw"""
using Reactant

requested_backend_id = only(ARGS)
Reactant.set_default_backend(requested_backend_id)
runtime = Reactant.XLA.default_backend()
observed_backend_id = String(Reactant.XLA.platform_name(runtime))
device_count = length(Reactant.addressable_devices())
println(
    "KAMERTON_REACTANT_RUNTIME_V1\t",
    observed_backend_id,
    "\t",
    Base.pkgversion(Reactant),
    "\t",
    device_count,
)
"""

function _probe_command(requested_backend_id::String)
    return _reactant_probe_command(_PROBE_SCRIPT, requested_backend_id)
end

function _bounded_output(output_pipe::Pipe, byte_limit::Int)
    byte_limit > 0 || throw(ArgumentError("probe output byte limit must be positive"))
    retained_bytes = UInt8[]
    exceeded_limit = false
    read_buffer = Vector{UInt8}(undef, min(byte_limit + 1, 1024))
    while true
        byte_count = readbytes!(output_pipe, read_buffer, length(read_buffer))
        byte_count == 0 && break
        retained_capacity = byte_limit + 1 - length(retained_bytes)
        if retained_capacity > 0
            append!(
                retained_bytes,
                @view(read_buffer[1:min(byte_count, retained_capacity)]),
            )
        end
        exceeded_limit |= length(retained_bytes) > byte_limit
    end
    return retained_bytes, exceeded_limit
end

function _reap_after_timeout(process::Base.Process)
    try
        process_exited(process) || kill(process)
    catch
        # The child may exit between the state check and signal delivery.
    end
    try
        wait(process)
    catch
        # The caller reports the timeout, which remains the primary failure.
    end
    return nothing
end

function _require_reactant_probe_limits(timeout_seconds, output_byte_limit)
    isfinite(timeout_seconds) && timeout_seconds > 0.0 ||
        throw(ArgumentError("probe timeout must be finite and positive"))
    output_byte_limit > 0 ||
        throw(ArgumentError("probe output byte limit must be positive"))
    return nothing
end

function _probe_timeout_seconds(command::Cmd)
    arguments = command.exec
    guard = normpath(joinpath(@__DIR__, "../../reactant_deprecation_guard.jl"))
    cache_option = findlast(startswith("--compiled-modules="), arguments)
    warning_option = findlast(startswith("--depwarn="), arguments)
    guarded =
        cache_option !== nothing &&
        arguments[cache_option] == "--compiled-modules=no" &&
        warning_option !== nothing &&
        arguments[warning_option] == "--depwarn=yes" &&
        any(1:(length(arguments)-1)) do index
            arguments[index] == "-L" && arguments[index+1] == guard
        end
    # Only the guarded child compiles its complete vendor closure from source.
    return guarded ? _GUARDED_PROBE_TIMEOUT_SECONDS : _PROBE_TIMEOUT_SECONDS
end

function _run_probe(
    command::Cmd;
    timeout_seconds::Float64 = _probe_timeout_seconds(command),
    output_byte_limit::Int = _PROBE_OUTPUT_BYTE_LIMIT,
)
    _require_reactant_probe_limits(timeout_seconds, output_byte_limit)
    output_pipe = Pipe()
    process = try
        run(pipeline(command, stdout = output_pipe, stderr = devnull); wait = false)
    catch
        close(output_pipe)
        throw(Kamerton.CapabilityRefused("reactant_runtime_probe_spawn_failed"))
    end
    close(output_pipe.in)
    output_task = @async _bounded_output(output_pipe, output_byte_limit)
    wait_status = try
        timedwait(() -> process_exited(process), timeout_seconds; pollint = 0.01)
    catch
        _reap_after_timeout(process)
        throw(Kamerton.CapabilityRefused("reactant_runtime_probe_wait_failed"))
    end
    if wait_status === :timed_out
        _reap_after_timeout(process)
        fetch(output_task)
        throw(Kamerton.CapabilityRefused("reactant_runtime_probe_timed_out"))
    end
    try
        wait(process)
    catch
        _reap_after_timeout(process)
        throw(Kamerton.CapabilityRefused("reactant_runtime_probe_wait_failed"))
    end
    retained_bytes, exceeded_limit = try
        fetch(output_task)
    catch
        throw(Kamerton.CapabilityRefused("reactant_runtime_probe_output_failed"))
    end
    exceeded_limit &&
        throw(Kamerton.CapabilityRefused("reactant_runtime_probe_output_exceeded"))
    success(process) || throw(Kamerton.CapabilityRefused("reactant_runtime_probe_failed"))
    isvalid(String, retained_bytes) ||
        throw(Kamerton.CapabilityRefused("reactant_runtime_probe_record_invalid"))
    return String(retained_bytes)
end

function _run_probe(
    requested_backend_id::String;
    timeout_seconds::Union{Nothing,Float64} = nothing,
    output_byte_limit::Int = _PROBE_OUTPUT_BYTE_LIMIT,
)
    command = _probe_command(requested_backend_id)
    return _run_probe(
        command;
        timeout_seconds = something(timeout_seconds, _probe_timeout_seconds(command)),
        output_byte_limit = output_byte_limit,
    )
end

function _probe_record(payload::String)
    records = filter(
        line -> startswith(line, _PROBE_RECORD_PREFIX * "\t"),
        split(payload, '\n'; keepempty = false),
    )
    length(records) == 1 ||
        throw(Kamerton.CapabilityRefused("reactant_runtime_probe_record_invalid"))
    fields = split(only(records), '\t'; keepempty = true)
    length(fields) == 4 ||
        throw(Kamerton.CapabilityRefused("reactant_runtime_probe_record_invalid"))
    fields[1] == _PROBE_RECORD_PREFIX ||
        throw(Kamerton.CapabilityRefused("reactant_runtime_probe_record_invalid"))
    observed_backend_id = fields[2]
    reactant_version = tryparse(VersionNumber, fields[3])
    reactant_version === nothing &&
        throw(Kamerton.CapabilityRefused("reactant_runtime_probe_record_invalid"))
    device_count = tryparse(UInt64, fields[4])
    device_count === nothing &&
        throw(Kamerton.CapabilityRefused("reactant_runtime_probe_record_invalid"))
    return observed_backend_id, reactant_version, device_count
end

function _observation_from_payload(requested_backend_id::String, payload::String)
    observed_backend_id, reactant_version, device_count = _probe_record(payload)
    observed_backend_id == requested_backend_id ||
        throw(Kamerton.CapabilityRefused("reactant_backend_substituted"))
    device_count > 0 || throw(Kamerton.CapabilityRefused("reactant_device_unavailable"))
    return ReactantRuntimeObservation(
        requested_backend_id,
        observed_backend_id,
        reactant_version,
        device_count,
    )
end

function probe_reactant_runtime(requested_backend_id::String)
    return _observation_from_payload(requested_backend_id, _run_probe(requested_backend_id))
end

# Linux x86-64 ABI constants verified against <dlfcn.h>, <link.h>, and <fcntl.h>.
const _LINUX_RTLD_DI_LINKMAP = Cint(2)
const _LINUX_OPEN_RDONLY_NOFOLLOW_CLOEXEC = Cint(0x000a0000)
const _LINUX_EINTR = Int32(4)

struct _LinuxLinkMap
    l_addr::UInt64
    l_name::Ptr{UInt8}
    l_ld::UInt64
end

@inline function _linux_makedev(major::UInt64, minor::UInt64)
    return ((major & UInt64(0xfffff000)) << 32) | ((major & UInt64(0x00000fff)) << 8) |
           ((minor & UInt64(0xffffff00)) << 12) | (minor & UInt64(0x000000ff))
end

function _reactant_handle_mapped_address(runtime_handle::Ptr{Cvoid})
    runtime_handle != C_NULL ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    link_map_ref = Ref{Ptr{_LinuxLinkMap}}(C_NULL)
    status = ccall(
        :dlinfo,
        Cint,
        (Ptr{Cvoid}, Cint, Ref{Ptr{_LinuxLinkMap}}),
        runtime_handle,
        _LINUX_RTLD_DI_LINKMAP,
        link_map_ref,
    )
    status == 0 && link_map_ref[] != C_NULL ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    dynamic_addr = unsafe_load(link_map_ref[]).l_ld
    dynamic_addr != UInt64(0) ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    return dynamic_addr
end

function _reactant_maps_range_contains(bounds_text::AbstractString, address::UInt64)
    bounds = split(bounds_text, '-'; limit = 2)
    length(bounds) == 2 || return false
    low = tryparse(UInt64, bounds[1]; base = 16)
    high = tryparse(UInt64, bounds[2]; base = 16)
    return low !== nothing && high !== nothing && low <= address < high
end

function _reactant_parse_maps_entry(dev_text::AbstractString, inode_text, path_text)
    dev_parts = split(dev_text, ':'; limit = 2)
    length(dev_parts) == 2 || return :invalid
    major = tryparse(UInt64, dev_parts[1]; base = 16)
    minor = tryparse(UInt64, dev_parts[2]; base = 16)
    inode = tryparse(UInt64, inode_text)
    (major === nothing || minor === nothing || inode === nothing) && return :invalid
    path = String(strip(path_text))
    (inode == UInt64(0) || isempty(path) || endswith(path, " (deleted)")) && return :invalid
    return (; major, minor, dev = _linux_makedev(major, minor), inode, path)
end

function _reactant_parse_maps_line(line::AbstractString, address::UInt64)
    parts = split(line; limit = 6)
    length(parts) >= 5 && _reactant_maps_range_contains(parts[1], address) || return nothing
    length(parts) == 6 || return :invalid
    return _reactant_parse_maps_entry(parts[4], parts[5], parts[6])
end

function _reactant_proc_maps_entry(address::UInt64; maps_path::String = "/proc/self/maps")
    matched = nothing
    try
        for line in eachline(maps_path)
            entry = _reactant_parse_maps_line(line, address)
            entry === nothing && continue
            (entry === :invalid || matched !== nothing) &&
                throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
            matched = entry
        end
    catch error
        error isa Kamerton.CapabilityRefused && rethrow()
        error isa Base.IOError || rethrow()
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    end
    matched === nothing && throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    return matched
end

function _reactant_fdinfo_mount_and_inode(fd::Cint)
    mount_id, inode = nothing, nothing
    try
        for line in eachline("/proc/self/fdinfo/$(Int(fd))")
            if startswith(line, "mnt_id:")
                mount_id = String(strip(chopprefix(line, "mnt_id:")))
            elseif startswith(line, "ino:")
                inode = tryparse(UInt64, strip(chopprefix(line, "ino:")))
            end
        end
    catch error
        error isa Base.IOError || rethrow()
        return nothing
    end
    (mount_id === nothing || inode === nothing) && return nothing
    return (; mount_id, inode)
end

function _reactant_btrfs_fields_match(fields, mapping)
    sep = findfirst(==("-"), fields)
    sep === nothing && return false
    sep + 1 <= length(fields) && fields[sep+1] == "btrfs" || return false
    dev_parts = split(fields[3], ':'; limit = 2)
    length(dev_parts) == 2 || return false
    return tryparse(UInt64, dev_parts[1]) == mapping.major &&
           tryparse(UInt64, dev_parts[2]) == mapping.minor
end

function _reactant_btrfs_mount_matches(
    mount_id::String,
    mapping;
    mountinfo_path::String = "/proc/self/mountinfo",
)
    try
        for line in eachline(mountinfo_path)
            fields = split(line)
            length(fields) >= 3 && fields[1] == mount_id || continue
            return _reactant_btrfs_fields_match(fields, mapping)
        end
    catch error
        error isa Base.IOError || rethrow()
        return false
    end
    return false
end

function _reactant_fd_matches_mapping(
    fd::Cint,
    file_stat,
    mapping;
    mountinfo_path::String = "/proc/self/mountinfo",
)
    isfile(file_stat) && UInt64(file_stat.inode) == mapping.inode || return false
    fd_target = try
        readlink("/proc/self/fd/$(Int(fd))")
    catch error
        error isa Base.IOError || rethrow()
        return false
    end
    !endswith(fd_target, " (deleted)") && fd_target == mapping.path || return false
    UInt64(file_stat.device) == mapping.dev && return true
    fdinfo = _reactant_fdinfo_mount_and_inode(fd)
    fdinfo !== nothing && fdinfo.inode == mapping.inode || return false
    return _reactant_btrfs_mount_matches(fdinfo.mount_id, mapping; mountinfo_path)
end

function _reactant_sha256_fd(fd::Cint)
    ctx = SHA.SHA256_CTX()
    buffer = Vector{UInt8}(undef, 1 << 20)
    while true
        count =
            ccall(:read, Cssize_t, (Cint, Ptr{UInt8}, Csize_t), fd, buffer, sizeof(buffer))
        if count > 0
            SHA.update!(ctx, view(buffer, 1:Int(count)))
        elseif count == 0
            return bytes2hex(SHA.digest!(ctx))
        else
            Base.Libc.errno() == _LINUX_EINTR && continue
            throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
        end
    end
end

function _reactant_resolve_runtime_library_path(
    runtime_handle,
    handle_path,
    runtime_version,
    declared_path,
    loaded_paths,
)
    runtime_version == v"0.0.451+0" &&
    runtime_handle isa Ptr{Cvoid} &&
    runtime_handle != C_NULL ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    loaded = try
        handle_path(runtime_handle)
    catch error
        error isa ErrorException || rethrow()
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    end
    _reactant_valid_runtime_library_path(loaded) &&
    _reactant_runtime_path_matches(loaded, declared_path) &&
    any(path -> _reactant_runtime_path_matches(path, loaded), loaded_paths) ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    return loaded
end

"""Bind the active CPU Reactant handle to its live kernel mapping and open file descriptor."""
function _reactant_cpu_runtime_library_observation(;
    loaded_paths = Reactant.Libdl.dllist(),
    declared_path = Reactant.Reactant_jll.libReactantExtra,
    runtime_handle = Reactant.Reactant_jll.libReactantExtra_handle,
    handle_path = Reactant.Libdl.dlpath,
    runtime_version = Base.pkgversion(Reactant.Reactant_jll),
    compute_sha256::Bool = false,
    maps_path::String = "/proc/self/maps",
    mountinfo_path::String = "/proc/self/mountinfo",
)
    loaded = _reactant_resolve_runtime_library_path(
        runtime_handle,
        handle_path,
        runtime_version,
        declared_path,
        loaded_paths,
    )
    mapping = _reactant_proc_maps_entry(
        _reactant_handle_mapped_address(runtime_handle);
        maps_path,
    )
    fd = ccall(:open, Cint, (Cstring, Cint), loaded, _LINUX_OPEN_RDONLY_NOFOLLOW_CLOEXEC)
    fd >= 0 || throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    try
        file_stat = stat(RawFD(fd))
        _reactant_fd_matches_mapping(fd, file_stat, mapping; mountinfo_path) ||
            throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
        runtime_sha256 = compute_sha256 ? _reactant_sha256_fd(fd) : nothing
        return (; runtime_path = loaded, runtime_sha256)
    finally
        ccall(:close, Cint, (Cint,), fd)
    end
end
