using System;
using System.Security.Cryptography;
using System.Text;

namespace Kamerton.Contracts.V1.Diagnostics;

/// <summary>
/// One family-owned identity encoding for detached diagnostic evidence; contains no formula or verdict.
/// </summary>
internal static class DiagnosticEvidenceIdentity
{
    internal static string Compute(
        string role,
        string configurationSha256,
        string generationId,
        Action<IncrementalHash> appendContent
    )
    {
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendText(hash, role);
        AppendText(hash, configurationSha256);
        AppendText(hash, generationId);
        appendContent(hash);
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    internal static void AppendSeries(IncrementalHash hash, string identity, DiagnosticNumericSeries values)
    {
        ArgumentNullException.ThrowIfNull(hash);
        ArgumentNullException.ThrowIfNull(values);
        AppendText(hash, identity);
        AppendUInt64(hash, checked((ulong)values.Count));
        AppendValues(hash, values);
    }

    internal static void AppendMatrix(IncrementalHash hash, string identity, DiagnosticNumericMatrix values)
    {
        ArgumentNullException.ThrowIfNull(hash);
        ArgumentNullException.ThrowIfNull(values);
        AppendText(hash, identity);
        AppendUInt64(hash, checked((ulong)values.RowCount));
        AppendUInt64(hash, checked((ulong)values.ColumnCount));
        AppendValues(hash, values.Values);
    }

    internal static void AppendText(IncrementalHash hash, string value)
    {
        hash.AppendData(Encoding.UTF8.GetBytes(value));
        hash.AppendData([0]);
    }

    private static void AppendValues(IncrementalHash hash, DiagnosticNumericSeries values)
    {
        for (int valueIndex = 0; valueIndex < values.Count; valueIndex++)
        {
            DiagnosticHash.AppendRawValue(hash, DiagnosticRawValue.Finite(values[valueIndex]));
        }
    }

    private static void AppendUInt64(IncrementalHash hash, ulong value)
    {
        DiagnosticHash.AppendRawValue(hash, DiagnosticRawValue.Unsigned(value));
    }
}
