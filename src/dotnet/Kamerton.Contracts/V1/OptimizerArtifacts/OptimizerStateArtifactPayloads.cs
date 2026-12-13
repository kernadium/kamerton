using System;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Bounded in-memory owned-byte form of the three-member result.</summary>
internal sealed class OptimizerStateArtifactPayloads
{
    private readonly byte[] descriptorBytes;
    private readonly byte[] neuronResetGenerationLedgerBytes;
    private readonly byte[] stateTensorPackBytes;

    private OptimizerStateArtifactPayloads(
        byte[] descriptorBytes,
        byte[] stateTensorPackBytes,
        byte[] neuronResetGenerationLedgerBytes
    )
    {
        this.descriptorBytes = RequireBounded(
            descriptorBytes,
            OptimizerStateArtifactCodec.MaximumBufferedDescriptorByteCount,
            "Descriptor"
        );
        this.stateTensorPackBytes = RequireBounded(
            stateTensorPackBytes,
            OptimizerTinyArtifactStageSet.MaximumMemberByteCount,
            "State TensorPack"
        );
        this.neuronResetGenerationLedgerBytes = RequireBounded(
            neuronResetGenerationLedgerBytes,
            OptimizerTinyArtifactStageSet.MaximumMemberByteCount,
            "Neuron reset generation ledger"
        );
    }

    internal ReadOnlySpan<byte> DescriptorBytes => descriptorBytes;

    internal ReadOnlySpan<byte> NeuronResetGenerationLedgerBytes => neuronResetGenerationLedgerBytes;

    internal ReadOnlySpan<byte> StateTensorPackBytes => stateTensorPackBytes;

    /// <summary>Captures hostile small buffers for the bounded in-memory codec API.</summary>
    internal static OptimizerStateArtifactPayloads Capture(
        ReadOnlySpan<byte> descriptorBytes,
        ReadOnlySpan<byte> stateTensorPackBytes,
        ReadOnlySpan<byte> neuronResetGenerationLedgerBytes
    )
    {
        return new OptimizerStateArtifactPayloads(
            CaptureBounded(
                descriptorBytes,
                OptimizerStateArtifactCodec.MaximumBufferedDescriptorByteCount,
                "Descriptor"
            ),
            CaptureBounded(
                stateTensorPackBytes,
                OptimizerTinyArtifactStageSet.MaximumMemberByteCount,
                "State TensorPack"
            ),
            CaptureBounded(
                neuronResetGenerationLedgerBytes,
                OptimizerTinyArtifactStageSet.MaximumMemberByteCount,
                "Neuron reset generation ledger"
            )
        );
    }

    internal static OptimizerStateArtifactPayloads FromSources(OptimizerStateArtifactSources sources)
    {
        ArgumentNullException.ThrowIfNull(sources);
        return new OptimizerStateArtifactPayloads(
            OptimizerBoundedByteSourceReader.ReadExact(
                sources.DescriptorSource,
                OptimizerStateArtifactCodec.MaximumBufferedDescriptorByteCount,
                "Descriptor"
            ),
            OptimizerBoundedByteSourceReader.ReadExact(
                sources.StateTensorPackSource,
                OptimizerTinyArtifactStageSet.MaximumMemberByteCount,
                "State TensorPack"
            ),
            OptimizerBoundedByteSourceReader.ReadExact(
                sources.NeuronResetGenerationLedgerSource,
                OptimizerTinyArtifactStageSet.MaximumMemberByteCount,
                "Neuron reset generation ledger"
            )
        );
    }

    internal OptimizerStateArtifactSources AsSources()
    {
        return OptimizerStateArtifactSources.Open(
            new OptimizerMemoryBoundedByteSource(descriptorBytes),
            new OptimizerMemoryBoundedByteSource(stateTensorPackBytes),
            new OptimizerMemoryBoundedByteSource(neuronResetGenerationLedgerBytes)
        );
    }

    private static byte[] CaptureBounded(ReadOnlySpan<byte> payload, ulong maximumByteCount, string role)
    {
        return !payload.IsEmpty && (ulong)payload.Length <= maximumByteCount
            ? payload.ToArray()
            : throw new OptimizerException($"{role} payload must be nonempty and within its bounded in-memory limit.");
    }

    private static byte[] RequireBounded(byte[]? payload, ulong maximumByteCount, string role)
    {
        return payload is not null && payload.Length != 0 && (ulong)payload.Length <= maximumByteCount
            ? payload
            : throw new OptimizerException($"{role} payload must be nonempty and within its bounded in-memory limit.");
    }
}
