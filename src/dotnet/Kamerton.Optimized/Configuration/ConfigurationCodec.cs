using System;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1;
using ContractsConfigurationCodec = Kamerton.Contracts.Configuration.ConfigurationCodec;

namespace Kamerton.Optimized.Configuration;

/// <summary>Authenticates and parses the closed configuration document.</summary>
internal static class ConfigurationCodec
{
    internal static ConfigurationCandidate Parse(
        ReadOnlySpan<byte> payload,
        int expectedByteCount,
        string expectedSha256
    )
    {
        Authenticate(payload, expectedByteCount, expectedSha256);
        try
        {
            byte[] canonical = ProtocolJson.Canonicalize(payload);
            if (!canonical.AsSpan().SequenceEqual(payload))
            {
                throw new ConfigurationCodecException("Configuration must be exact RFC 8785 canonical JSON.");
            }

            using JsonDocument document = JsonDocument.Parse(payload.ToArray());
            RawConfigurationDocument parsed = ConfigurationJsonParser.ParseRaw(document.RootElement, allowMuon: false);
            ConfigurationCandidate candidate = new(
                parsed.ContractId,
                parsed.ModelConfiguration,
                parsed.WorkloadConfiguration,
                parsed.OptimizerConfiguration,
                parsed.ExecutionConfiguration
            );
            byte[] reconstructed = ContractsConfigurationCodec.WriteCanonical(
                candidate.ContractId,
                candidate.ExecutionConfiguration,
                candidate.ModelConfiguration,
                candidate.WorkloadConfiguration,
                candidate.OptimizerConfiguration
            );
            return reconstructed.AsSpan().SequenceEqual(payload)
                ? candidate
                : throw new ConfigurationCodecException(
                    "Configuration fields do not reproduce the authenticated document."
                );
        }
        catch (ConfigurationException error)
        {
            throw new ConfigurationCodecException(error.Message, error);
        }
        catch (Exception error) when (error is JsonException or ArgumentException or FormatException)
        {
            throw error is ConfigurationCodecException
                ? error
                : new ConfigurationCodecException("Configuration document is invalid.", error);
        }
    }

    internal static byte[] Serialize(ConfigurationRecord configuration)
    {
        ArgumentNullException.ThrowIfNull(configuration);
        return ContractsConfigurationCodec.WriteCanonical(
            ConfigurationRecord.ContractId,
            configuration.ExecutionConfiguration,
            configuration.ModelConfiguration,
            configuration.WorkloadConfiguration,
            configuration.OptimizerConfiguration
        );
    }

    internal static string ComputeSha256(ReadOnlySpan<byte> payload)
    {
        return Convert.ToHexStringLower(SHA256.HashData(payload));
    }

    private static void Authenticate(ReadOnlySpan<byte> payload, int expectedByteCount, string expectedSha256)
    {
        ArgumentNullException.ThrowIfNull(expectedSha256);
        if (payload.Length != expectedByteCount || !HexDigestFormat.IsLowerSha256(expectedSha256))
        {
            throw new ConfigurationCodecException("Configuration outer identity is invalid.");
        }

        byte[] expectedDigest = Convert.FromHexString(expectedSha256);
        Span<byte> observedDigest = stackalloc byte[SHA256.HashSizeInBytes];
        _ = SHA256.HashData(payload, observedDigest);
        if (!CryptographicOperations.FixedTimeEquals(expectedDigest, observedDigest))
        {
            throw new ConfigurationCodecException("Configuration SHA-256 does not match.");
        }
    }
}

/// <summary>Raised when configuration bytes fail authentication, syntax, or closure.</summary>
internal sealed class ConfigurationCodecException : ArgumentException
{
    internal ConfigurationCodecException(string message, Exception? innerException = null)
        : base(message, innerException) { }
}
