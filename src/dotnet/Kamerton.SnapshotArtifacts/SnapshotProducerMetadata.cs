using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;

namespace Kamerton.SnapshotArtifacts;

/// <summary>
/// Inlines orchestration-supplied source facts and exact runtime assembly/embedded-lock bytes; never queries Git.
/// </summary>
internal sealed class SnapshotProducerMetadata
{
    private readonly Assembly owner;
    private readonly string familyId;
    private readonly string engineId;
    private readonly (string Name, string Version)[] extraToolchain;
    private readonly ConcurrentDictionary<
        (Assembly Entry, string? ProcessPath),
        KeyValuePair<string, string>[]
    > cachedBuildArtifacts = new();

    internal SnapshotProducerMetadata(
        Assembly owner,
        string familyId,
        string engineId,
        IReadOnlyList<(string Name, string Version)>? extraToolchain = null
    )
    {
        this.owner = owner;
        this.familyId = familyId;
        this.engineId = engineId;
        this.extraToolchain = extraToolchain is null ? [] : [.. extraToolchain];
        Dictionary<string, string?> metadata = owner
            .GetCustomAttributes<AssemblyMetadataAttribute>()
            .ToDictionary(attribute => attribute.Key, attribute => attribute.Value, StringComparer.Ordinal);
        string[] roots = RequireMetadata(metadata, "Kamerton.SourceRoots").Split('|');
        const string Prefix = "src/dotnet/";
        if (
            roots.Length == 0
            || roots.Any(root =>
                !root.StartsWith(Prefix, StringComparison.Ordinal)
                || root[Prefix.Length..].Contains('/', StringComparison.Ordinal)
                || !root[Prefix.Length..].StartsWith("Kamerton.", StringComparison.Ordinal)
            )
            || roots.Distinct(StringComparer.Ordinal).Count() != roots.Length
        )
        {
            throw new InvalidOperationException(
                "Snapshot source roots must be unique .NET project paths from the SDK build. "
                    + "This keeps result provenance tied to actual consumed projects. Rebuild from the declared project graph; "
                    + "do not supply a manual roster or substitute another engine. Runtime source/build integrity is non-waivable."
            );
        }
        Projects = Array.AsReadOnly(
            roots.Select(root => root[Prefix.Length..]).Order(StringComparer.Ordinal).ToArray()
        );
    }

    internal IReadOnlyList<string> Projects { get; }

    internal JsonElement ReadActual(SnapshotSourceContext? context)
    {
        Dictionary<string, string?> metadata = owner
            .GetCustomAttributes<AssemblyMetadataAttribute>()
            .ToDictionary(attribute => attribute.Key, attribute => attribute.Value, StringComparer.Ordinal);
        JsonElement source = ReadSource(context);
        string sdk = RequireMetadata(metadata, "Kamerton.DotnetSdk");
        Assembly entry = Assembly.GetEntryAssembly()
            ?? throw new InvalidOperationException("Snapshot production requires the actual engine entry assembly.");
        if (entry.GetName().Name != owner.GetName().Name + ".Runner")
        {
            throw new InvalidOperationException("Snapshot production requires the shipped engine executable.");
        }

        SortedDictionary<string, string> locks = [with(StringComparer.Ordinal)];
        foreach (string project in Projects)
        {
            locks.Add(
                "src/dotnet/" + project + "/packages.lock.json",
                Convert.ToHexStringLower(SHA256.HashData(ReadResource("Locks." + project)))
            );
        }

        SortedDictionary<string, string> toolchain = [with(StringComparer.Ordinal)];
        toolchain.Add("dotnet_runtime", RuntimeInformation.FrameworkDescription);
        toolchain.Add("dotnet_sdk", sdk);
        foreach ((string name, string version) in extraToolchain)
        {
            toolchain.Add(name, version);
        }

        return JsonSerializer.SerializeToElement(
            new
            {
                implementation = new
                {
                    projection_id = "csharp_dotnet",
                    family_id = familyId,
                    engine_id = engineId,
                    registered = true,
                },
                source,
                toolchain = toolchain.Select(pair => new { name = pair.Key, version = pair.Value }),
                dependency_locks = new
                {
                    files = locks.Select(pair => new { path = pair.Key, sha256 = pair.Value }),
                    absence_reason = (string?)null,
                },
                build_artifacts = new
                {
                    files = BuildArtifacts(entry).Select(pair => new { path = pair.Key, sha256 = pair.Value }),
                    absence_reason = (string?)null,
                },
            }
        );
    }

    internal JsonElement ReadSource(SnapshotSourceContext? context)
    {
        if (context is null)
        {
            throw new InvalidOperationException("Snapshot production requires a valid orchestration source context.");
        }

        return JsonSerializer.SerializeToElement(
            new
            {
                commit = context.Commit,
                tree = context.Tree,
                roots = Projects.Select(project => "src/dotnet/" + project),
            }
        );
    }

    internal byte[] ReadResource(string suffix)
    {
        using Stream stream = owner.GetManifestResourceStream(owner.GetName().Name + ".Producer." + suffix)
            ?? throw new InvalidOperationException("A required build-consumed snapshot identity resource is missing.");
        using MemoryStream bytes = new();
        stream.CopyTo(bytes);
        return bytes.ToArray();
    }

    private static string RequireMetadata(Dictionary<string, string?> metadata, string name)
    {
        return metadata.TryGetValue(name, out string? value) && !string.IsNullOrWhiteSpace(value)
            ? value
            : throw new InvalidOperationException("Snapshot production requires build metadata " + name + ".");
    }

    private KeyValuePair<string, string>[] BuildArtifacts(Assembly entry)
    {
        return cachedBuildArtifacts.GetOrAdd((entry, Environment.ProcessPath), key =>
            ComputeBuildArtifacts(key.Entry, key.ProcessPath)
        );
    }

    private KeyValuePair<string, string>[] ComputeBuildArtifacts(Assembly entry, string? process)
    {
        SortedDictionary<string, string> artifacts = [with(StringComparer.Ordinal)];
        foreach (string project in Projects)
        {
            Assembly assembly = project == entry.GetName().Name ? entry : Assembly.Load(new AssemblyName(project));
            if (string.IsNullOrEmpty(assembly.Location))
            {
                throw new InvalidOperationException("A required executed application assembly has no retained bytes.");
            }

            artifacts.Add(Path.GetFileName(assembly.Location), HashFile(assembly.Location));
        }

        string directory = Path.GetDirectoryName(entry.Location)!;
        foreach (string suffix in new[] { ".deps.json", ".runtimeconfig.json" })
        {
            string name = entry.GetName().Name + suffix;
            artifacts.Add(name, HashFile(Path.Combine(directory, name)));
        }

        if (process is not null && Path.GetDirectoryName(process) == directory)
        {
            // The shipped apphost alias and original apphost are byte-identical; relocation does not rename this
            // logical build artifact.
            artifacts.Add(
                owner.GetName().Name + ".Runner" + (OperatingSystem.IsWindows() ? ".exe" : ""),
                HashFile(process)
            );
        }

        return [.. artifacts];
    }

    private static string HashFile(string path)
    {
        using FileStream bytes = File.OpenRead(path);
        return Convert.ToHexStringLower(SHA256.HashData(bytes));
    }
}
