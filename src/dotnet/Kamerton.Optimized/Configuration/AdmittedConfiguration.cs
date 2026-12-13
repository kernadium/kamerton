using System;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Optimized.Configuration;

/// <summary>Authenticated configuration whose typed values retain their exact byte identity.</summary>
internal sealed class AdmittedConfiguration : IAdmittedConfiguration
{
    private readonly byte[] canonicalBytes;
    private readonly ConfigurationRecord record;

    private AdmittedConfiguration(ConfigurationRecord record, byte[] canonicalBytes, string configurationSha256)
    {
        this.record = record;
        this.canonicalBytes = canonicalBytes;
        ConfigurationSha256 = configurationSha256;
    }

    internal int ByteCount => canonicalBytes.Length;

    public string ConfigurationSha256 { get; }

    internal ExecutionConfiguration ExecutionConfiguration => record.ExecutionConfiguration;

    public ModelConfiguration ModelConfiguration => record.ModelConfiguration;

    public WorkloadConfiguration? WorkloadConfiguration => record.WorkloadConfiguration;

    public OptimizerConfiguration? OptimizerConfiguration => record.OptimizerConfiguration;

    internal static AdmittedConfiguration Admit(
        ReadOnlySpan<byte> payload,
        int expectedByteCount,
        string expectedSha256
    )
    {
        byte[] snapshot = payload.ToArray();
        ConfigurationCandidate candidate = ConfigurationCodec.Parse(snapshot, expectedByteCount, expectedSha256);
        ConfigurationRecord record = ConfigurationValidator.Validate(candidate);
        byte[] reconstructed = ConfigurationCodec.Serialize(record);
        if (!snapshot.AsSpan().SequenceEqual(reconstructed))
        {
            throw new ConfigurationCodecException("Configuration typed values do not reproduce authenticated bytes.");
        }

        return new AdmittedConfiguration(record, snapshot, ConfigurationCodec.ComputeSha256(snapshot));
    }

    internal byte[] Serialize()
    {
        byte[] serialized = ConfigurationCodec.Serialize(record);
        return serialized.AsSpan().SequenceEqual(canonicalBytes)
            ? serialized
            : throw new ConfigurationCodecException(
                "Configuration typed values no longer reproduce authenticated bytes."
            );
    }
}
