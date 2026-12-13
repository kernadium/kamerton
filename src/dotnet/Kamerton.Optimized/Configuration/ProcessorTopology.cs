using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;

namespace Kamerton.Optimized.Configuration;

/// <summary>
/// The default number of row workers: one per physical core among the CPUs this process may run on.
/// </summary>
/// <remarks>
/// <para>
/// It depends only on the machine, so it is read once, when the type is first used. Two logical CPUs of one core
/// share that core's execution units, so a second worker on the same core adds little to these compute-bound rows.
/// </para>
/// <para>
/// The count never exceeds <see cref="Environment.ProcessorCount"/>, which already honours the affinity mask, a
/// container's CPU quota and DOTNET_PROCESSOR_COUNT: each of them can lower the default, none can raise it. Where
/// the Linux topology files cannot be read, every logical CPU that count allows gets a worker. The count only decides
/// how many workers share the work; each output element keeps one owner and its own order of sums, so results never
/// depend on it.
/// </para>
/// </remarks>
internal static class ProcessorTopology
{
    internal static int DefaultWorkerCount { get; } =
        PhysicalCoreCount("/proc/self/status", "/sys/devices/system/cpu", Environment.ProcessorCount);

    /// <summary>
    /// Counts the distinct cores of the allowed CPUs, at most <paramref name="processorCount"/>; when the allowed CPUs
    /// or any of their cores cannot be read, returns <paramref name="processorCount"/> itself.
    /// </summary>
    /// <param name="statusPath">The process status file whose Cpus_allowed_list line names the allowed CPUs.</param>
    /// <param name="cpuRoot">The folder holding one cpuN folder, with its topology, per logical CPU.</param>
    /// <param name="processorCount">The runtime's logical CPU count, which the result never exceeds.</param>
    internal static int PhysicalCoreCount(string statusPath, string cpuRoot, int processorCount)
    {
        int logicalLimit = Math.Max(processorCount, 1);
        int[]? allowedCpus = AllowedCpus(statusPath);
        if (allowedCpus is null)
        {
            return logicalLimit;
        }
        // Logical CPUs of one core list the same siblings, so each distinct sibling list is one core.
        HashSet<string> cores = [with(StringComparer.Ordinal)];
        foreach (int cpu in allowedCpus)
        {
            string? siblings = CoreSiblings(cpuRoot, cpu);
            if (siblings is null)
            {
                return logicalLimit;
            }
            cores.Add(siblings);
        }
        return Math.Clamp(cores.Count, 1, logicalLimit);
    }

    /// <summary>Parses a Linux CPU list such as "0-3,8,10-11" into its CPU numbers; null if malformed.</summary>
    internal static int[]? ParseCpuList(string list)
    {
        List<int> cpus = [];
        foreach (string part in list.Trim().Split(','))
        {
            string[] bounds = part.Split('-');
            if (
                bounds.Length > 2
                || !int.TryParse(bounds[0], NumberStyles.None, CultureInfo.InvariantCulture, out int first)
                || !int.TryParse(bounds[^1], NumberStyles.None, CultureInfo.InvariantCulture, out int last)
                || last < first
            )
            {
                return null;
            }
            for (int cpu = first; cpu <= last; cpu++)
            {
                cpus.Add(cpu);
            }
        }
        return [.. cpus];
    }

    private static int[]? AllowedCpus(string statusPath)
    {
        const string Field = "Cpus_allowed_list:";
        foreach (string line in ReadLines(statusPath))
        {
            if (line.StartsWith(Field, StringComparison.Ordinal))
            {
                return ParseCpuList(line[Field.Length..]);
            }
        }
        return null;
    }

    /// <summary>The CPUs sharing <paramref name="cpu"/>'s core, as the kernel lists them; null if unreadable.</summary>
    private static string? CoreSiblings(string cpuRoot, int cpu)
    {
        string topology = Path.Combine(cpuRoot, "cpu" + cpu.ToString(CultureInfo.InvariantCulture), "topology");
        // Newer kernels name the list core_cpus_list; older ones only have thread_siblings_list.
        foreach (string name in new[] { "core_cpus_list", "thread_siblings_list" })
        {
            string[] lines = ReadLines(Path.Combine(topology, name));
            if (lines.Length > 0 && lines[0].Trim().Length > 0)
            {
                return lines[0].Trim();
            }
        }
        return null;
    }

    private static string[] ReadLines(string path)
    {
        try
        {
            return File.ReadAllLines(path);
        }
        catch (Exception error)
            when (error is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            return []; // An unreadable file means the topology is unknown, never an error.
        }
    }
}
