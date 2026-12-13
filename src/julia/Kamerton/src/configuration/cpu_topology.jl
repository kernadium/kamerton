"""
Physical-core and CPU affinity topology detection shared across all Julia backends
and the launcher. Both use the process affinity mask.
"""

"""Parse a Linux CPU list such as `0-3,8,10-11` into concrete CPU ordinals."""
function _parse_cpu_list(text::AbstractString)
    cpu_numbers = Int[]
    for range_text in split(strip(text), ','; keepempty = false)
        bounds = parse.(Int, split(range_text, '-'))
        length(bounds) in (1, 2) || throw(ArgumentError("malformed CPU list: $text"))
        first(bounds) <= last(bounds) || throw(ArgumentError("malformed CPU list: $text"))
        append!(cpu_numbers, first(bounds):last(bounds))
    end
    return cpu_numbers
end

"""
Resolve physical cores among the CPUs this process may run on alongside its resolution basis.

Single fail-closed Linux rule shared with `kamerton-julia-threads.in`: read
`Cpus_allowed_list` from `status_path` (throwing `ArgumentError` if `status_path` is
unreadable, missing `Cpus_allowed_list:`, malformed, or empty), count distinct non-empty
`(physical_package_id, core_id)` pairs under `topology_root/cpu<N>/topology`
(`sysfs_physical_cores`), or count the allowed logical CPUs from `Cpus_allowed_list` when
any allowed CPU's sysfs topology file is absent or empty (`procfs_allowed_logical_cpus`).
"""
function allowed_physical_cores_with_basis(;
    status_path::AbstractString = "/proc/self/status",
    topology_root::AbstractString = "/sys/devices/system/cpu",
)
    isfile(status_path) || throw(
        ArgumentError("cannot determine allowed physical cores: unreadable $status_path"),
    )
    status_lines = readlines(status_path)
    line_index = findfirst(startswith("Cpus_allowed_list:"), status_lines)
    line_index === nothing &&
        throw(ArgumentError("missing Cpus_allowed_list in $status_path"))
    allowed_text = split(status_lines[line_index], ':'; limit = 2)[2]
    allowed_cpus = _parse_cpu_list(allowed_text)
    isempty(allowed_cpus) && throw(ArgumentError("empty Cpus_allowed_list in $status_path"))
    cores = Set{Tuple{String,String}}()
    for cpu_number in allowed_cpus
        topology = joinpath(topology_root, "cpu$cpu_number", "topology")
        package_path = joinpath(topology, "physical_package_id")
        core_path = joinpath(topology, "core_id")
        if !(isfile(package_path) && isfile(core_path))
            return (; count = length(allowed_cpus), basis = "procfs_allowed_logical_cpus")
        end
        package_id = strip(read(package_path, String))
        core_id = strip(read(core_path, String))
        if isempty(package_id) || isempty(core_id)
            return (; count = length(allowed_cpus), basis = "procfs_allowed_logical_cpus")
        end
        push!(cores, (String(package_id), String(core_id)))
    end
    return (; count = length(cores), basis = "sysfs_physical_cores")
end

const _HOST_TARGET_IDENTITY_SCHEME = "julia_machine_cpu_tuple"

"""Observe this process's host target identity `(Sys.MACHINE, Sys.CPU_NAME)` as RFC 8785 JSON, or `nothing` if empty."""
function _host_target_identity_value()
    machine, cpu = String(Sys.MACHINE), String(Sys.CPU_NAME)
    !isempty(machine) && !isempty(cpu) || return nothing
    return String(_canonical_json(Any[machine, cpu]))
end
