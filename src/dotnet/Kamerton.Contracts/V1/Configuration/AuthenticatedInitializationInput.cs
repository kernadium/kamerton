using System;
using System.Globalization;
using System.Text;
using System.Text.Json;

namespace Kamerton.Contracts.V1.Configuration;

/// <summary>Explicit initialization input authenticated separately from model and workload identities.</summary>
/// <remarks>
/// Only the exact one-field canonical JSON document with its containing byte count and SHA-256 can create this value.
/// </remarks>
public sealed record class AuthenticatedInitializationInput
{
    private AuthenticatedInitializationInput(ulong parameterSeed)
    {
        ParameterSeed = parameterSeed;
    }

    /// <summary>Gets the unsigned seed used by initialization and retained reset lineage.</summary>
    public ulong ParameterSeed { get; }

    /// <summary>
    /// Authenticates and decodes the closed initialization input without defaults or numeric seed coercion.
    /// </summary>
    /// <param name="payload">
    /// Exact canonical UTF-8 bytes containing only parameter_seed as 0x plus sixteen lowercase hex digits.
    /// </param>
    /// <param name="expectedByteCount">Exact byte count supplied by the containing boundary.</param>
    /// <param name="expectedSha256">Exact lowercase SHA-256 supplied by the containing boundary.</param>
    /// <returns>The immutable authenticated unsigned seed input.</returns>
    public static AuthenticatedInitializationInput Parse(
        ReadOnlySpan<byte> payload,
        int expectedByteCount,
        string expectedSha256
    )
    {
        using JsonDocument document = InitializationJson.Authenticate(payload, expectedByteCount, expectedSha256);
        InitializationJson.RequireFields(document.RootElement, ["parameter_seed"]);
        return new AuthenticatedInitializationInput(
            InitializationJson.ReadSeed(document.RootElement.GetProperty("parameter_seed"))
        );
    }

    internal static byte[] EncodeSeed(ulong parameterSeed)
    {
        return Encoding.UTF8.GetBytes(
            "{\"parameter_seed\":\"0x" + parameterSeed.ToString("x16", CultureInfo.InvariantCulture) + "\"}"
        );
    }
}
