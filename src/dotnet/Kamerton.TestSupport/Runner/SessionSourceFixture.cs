using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Session;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.TestSupport.Runner;

/// <summary>Large explicit carrier claims for parser controls, not authenticated build evidence.</summary>
internal sealed class SessionSourceFixture : IDisposable
{
    internal static readonly string Nonce = new('a', 32);
    internal static readonly string Tree = new('2', 40);

    internal SessionSourceFixture()
    {
        DirectoryPath = Path.Combine(Path.GetTempPath(), "session-source-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(DirectoryPath);
        SnapshotVersions versions = SnapshotVersions.ReadEmbedded();
        Projection = JsonSerializer
            .SerializeToNode(
                new
                {
                    source_commit = (string?)null,
                    source_tree = Tree,
                    source_object_format = "sha1",
                    source_input_paths = Enumerable
                        .Range(0, 2000)
                        .Select(index =>
                            "src/"
                            + index.ToString("D5", CultureInfo.InvariantCulture)
                            + "/"
                            + new string('p', 70)
                            + ".cs"
                        )
                        .ToArray(),
                    spec_versions = versions.SpecVersions,
                    file_format_versions = versions.FileFormatVersions,
                    protocol_versions = versions.ProtocolVersions,
                }
            )!
            .AsObject();
        Write();
    }

    internal string DirectoryPath { get; }
    internal string RequestPath => Path.Combine(DirectoryPath, "request.json");
    internal string ArtifactPath => Path.Combine(DirectoryPath, OrdinarySessionSourceArtifact.FileName);
    internal JsonObject Projection { get; }
    internal byte[] Bytes { get; private set; } = [];
    internal string Reference { get; private set; } = string.Empty;

    internal static byte[] Canonical(object value)
    {
        return ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(value));
    }

    /// <summary>Decodes every framed JSON control message from a complete response buffer.</summary>
    internal static JsonElement[] ReadAllResponseFrames(MemoryStream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        stream.Position = 0;
        List<JsonElement> frames = [];
        while (stream.Position < stream.Length)
        {
            frames.Add(OrdinarySessionJson.Parse(OrdinarySessionWire.Read(stream)));
        }
        return [.. frames];
    }

    /// <summary>
    /// Drains a response stream under explicit byte and time bounds and decodes every framed message.
    /// </summary>
    internal static async Task<JsonElement[]> DrainResponseFramesAsync(
        Stream stream,
        TimeSpan timeout,
        int maximumBytes = RunnerRequestMechanics.MaximumRequestByteCount,
        CancellationToken cancellationToken = default
    )
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(timeout, TimeSpan.Zero);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maximumBytes);
        using CancellationTokenSource timeoutCancellation = CancellationTokenSource.CreateLinkedTokenSource(
            cancellationToken
        );
        timeoutCancellation.CancelAfter(timeout);
        using MemoryStream buffer = new();
        byte[] chunk = new byte[4096];
        int total = 0;
        try
        {
            while (true)
            {
                int read = await stream.ReadAsync(chunk, timeoutCancellation.Token);
                if (read == 0)
                {
                    break;
                }
                total = checked(total + read);
                if (total > maximumBytes)
                {
                    throw new InvalidDataException("Ordinary session response stream exceeds the test drain budget.");
                }
                buffer.Write(chunk, 0, read);
            }
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            throw new TimeoutException("Ordinary session response stream drain timed out.");
        }

        return ReadAllResponseFrames(buffer);
    }

    internal void Write()
    {
        Bytes = Canonical(Projection);
        File.WriteAllBytes(ArtifactPath, Bytes);
        Reference = Encoding.UTF8.GetString(
            Canonical(
                new
                {
                    path = OrdinarySessionSourceArtifact.FileName,
                    byte_count = Bytes.Length,
                    sha256 = Convert.ToHexStringLower(SHA256.HashData(Bytes)),
                }
            )
        );
    }

    internal JsonElement Read()
    {
        return OrdinarySessionSourceArtifact.Read(RequestPath, Reference);
    }

    public void Dispose()
    {
        Directory.Delete(DirectoryPath, recursive: true);
    }
}
