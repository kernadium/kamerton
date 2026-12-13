using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;

namespace Kamerton.Optimized.Engine.Parameter;

/// <summary>A runtime LIMIT, not sampled availability or a memory reservation.</summary>
internal sealed record MaterializationLimit(ulong ByteCount, string Source);

/// <summary>A known-byte lower bound exceeds a queried or injected capacity limit.</summary>
internal sealed class MaterializationCapacityException : InvalidOperationException
{
    internal MaterializationCapacityException(string message)
        : base(message) { }
}

/// <summary>Linux runtime_query of physical and visible process-cgroup capacity.</summary>
internal static class MaterializationCapacity
{
    internal static MaterializationLimit? HostLimit(string procRoot = "/proc")
    {
        List<MaterializationLimit> limits = [];
        foreach (string line in ReadLines(Path.Combine(procRoot, "meminfo")))
        {
            string[] fields = line.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            if (
                fields is ["MemTotal:", string count, "kB"]
                && ulong.TryParse(count, NumberStyles.None, CultureInfo.InvariantCulture, out ulong kibibytes)
                && kibibytes > 0
                && kibibytes <= ulong.MaxValue / 1024
            )
            {
                limits.Add(new(checked(kibibytes * 1024), "runtime_query:MemTotal"));
            }
        }

        string? processPath = ReadLines(Path.Combine(procRoot, "self/cgroup"))
            .FirstOrDefault(line => line.StartsWith("0::", StringComparison.Ordinal))
            ?[3..];
        if (processPath is not null)
        {
            foreach (string mount in ReadLines(Path.Combine(procRoot, "self/mountinfo")))
            {
                try
                {
                    AddCgroupLimits(limits, mount, processPath);
                }
                catch (Exception error)
                    when (error
                            is ArgumentException
                                or NotSupportedException
                                or IOException
                                or UnauthorizedAccessException
                    )
                {
                    // Unusable query components do not erase other observed limits.
                }
            }
        }
        return limits.OrderBy(limit => limit.ByteCount).FirstOrDefault();
    }

    private static void AddCgroupLimits(List<MaterializationLimit> limits, string mount, string processPath)
    {
        string[] halves = mount.Split(" - ", 2, StringSplitOptions.None);
        if (halves.Length != 2 || !halves[1].StartsWith("cgroup2 ", StringComparison.Ordinal))
        {
            return;
        }
        string[] fields = halves[0].Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (fields.Length < 5)
        {
            return;
        }
        string mountRoot = UnescapeMount(fields[3]).TrimEnd('/');
        if (processPath != mountRoot && !processPath.StartsWith(mountRoot + "/", StringComparison.Ordinal))
        {
            return; // Unrelated bind-mounted subtrees are not process limits.
        }
        string mountPath = UnescapeMount(fields[4]);
        string root = Path.GetFullPath(mountPath);
        string? current = CgroupCurrentPath(root, mountRoot, processPath);
        if (current is null)
        {
            return;
        }
        while (true)
        {
            string path = Path.Combine(current, "memory.max");
            string? value = ReadLines(path).FirstOrDefault()?.Trim();
            if (ulong.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out ulong bytes))
            {
                limits.Add(new(bytes, "runtime_query:" + path));
            }
            if (current == root)
            {
                break;
            }
            current = Path.GetDirectoryName(current)!;
        }
    }

    private static string? CgroupCurrentPath(string root, string mountRoot, string processPath)
    {
        string relative = processPath.StartsWith(mountRoot + "/", StringComparison.Ordinal)
            ? processPath[(mountRoot.Length + 1)..]
            : "";
        string current = Path.GetFullPath(Path.Combine(root, relative));
        return current == root || current.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.Ordinal)
            ? current
            : null;
    }

    private static string UnescapeMount(string value)
    {
        return value
            .Replace("\\040", " ", StringComparison.Ordinal)
            .Replace("\\011", "\t", StringComparison.Ordinal)
            .Replace("\\012", "\n", StringComparison.Ordinal)
            .Replace("\\134", "\\", StringComparison.Ordinal);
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
            return []; // Unknown query does not manufacture a refusal.
        }
    }
}
