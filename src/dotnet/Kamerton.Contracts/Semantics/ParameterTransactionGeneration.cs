using System;
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;

namespace Kamerton.Contracts.Semantics;

/// <summary>
/// Derives domain-separated transaction freshness independent of the primary parameter content fingerprint.
/// </summary>
internal static class ParameterTransactionGeneration
{
    internal static ParameterGenerationId Derive(
        string domain,
        ParameterGenerationId predecessor,
        ParameterGenerationId fingerprint,
        string? transactionIdentity
    )
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(domain);
        ArgumentNullException.ThrowIfNull(predecessor);
        ArgumentNullException.ThrowIfNull(fingerprint);
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Append(hash, domain);
        Append(hash, predecessor.Value);
        // Direct native parameter replacements carry no graph or optimizer authority; runner transactions supply
        // theirs explicitly.
        Append(hash, transactionIdentity ?? "native-parameter-replacement");
        Append(hash, fingerprint.Value);
        return ParameterGenerationId.FromSha256(hash.GetHashAndReset());
    }

    private static void Append(IncrementalHash hash, string value)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(value);
        Span<byte> length = stackalloc byte[sizeof(ulong)];
        BinaryPrimitives.WriteUInt64LittleEndian(length, checked((ulong)bytes.Length));
        hash.AppendData(length);
        hash.AppendData(bytes);
    }
}
