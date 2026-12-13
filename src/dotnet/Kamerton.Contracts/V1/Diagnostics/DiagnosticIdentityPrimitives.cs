using System;
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;

namespace Kamerton.Contracts.V1.Diagnostics;

internal static class DiagnosticSnapshotIdentity
{
    internal static string Compute(
        string configurationSha256,
        string engineIdentitySha256,
        string? optimizerIdentitySha256
    )
    {
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        DiagnosticHash.AppendText(hash, "kamerton.diagnostic-snapshot/v1");
        DiagnosticHash.AppendText(hash, configurationSha256);
        DiagnosticHash.AppendText(hash, engineIdentitySha256);
        DiagnosticHash.AppendText(hash, optimizerIdentitySha256 ?? "no_optimizer_snapshot");
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }
}

internal static class DiagnosticHash
{
    internal static void AppendRawValue(IncrementalHash hash, DiagnosticRawValue value)
    {
        Span<byte> encoded = stackalloc byte[sizeof(ulong)];
        ulong bits =
            value.NumericKind == DiagnosticNumericKind.UnsignedCount
                ? value.Count
                : unchecked((ulong)BitConverter.DoubleToInt64Bits(value.Number));
        BinaryPrimitives.WriteUInt64LittleEndian(encoded, bits);
        hash.AppendData(encoded);
    }

    internal static void AppendText(IncrementalHash hash, string value)
    {
        hash.AppendData(Encoding.UTF8.GetBytes(value));
        hash.AppendData([0]);
    }
}
