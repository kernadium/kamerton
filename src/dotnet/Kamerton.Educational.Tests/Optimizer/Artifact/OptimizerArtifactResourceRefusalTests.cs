using System;
using System.IO;
using System.Text;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Tests.Optimizer.State;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Artifact;

/// <summary>Verifies hostile optimizer artifact extents refuse before source transfer.</summary>
public sealed class OptimizerArtifactResourceRefusalTests
{
    /// <summary>Verifies a descriptor cannot force hashing beyond the live ledger bound.</summary>
    [Fact]
    public void ShouldRefuseBeforeOpeningSourceWhenLedgerIdentityIsOversized()
    {
        // Given: an otherwise valid descriptor declaring one byte above the live ledger maximum
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        OptimizerStateArtifactPayloads payloads = context.Dump();
        OptimizerStateArtifact original = OptimizerStateCodecTestContext.Descriptor(payloads);
        CountingLedgerByteSource oversizedLedger = new(
            ResetLedgerStreamingCodec.MaximumByteCount(context.ParameterPlan) + 1UL
        );
        OptimizerStateArtifact changed = new(
            original.ConfigurationSha256,
            original.OptimizerStateCompatibility,
            original.OptimizerVariant,
            original.ParameterGenerationId,
            original.StateTensorPack,
            new PayloadIdentity(oversizedLedger.ByteCount, original.NeuronResetGenerationLedger.Sha256)
        );
        byte[] descriptorBytes = OptimizerStateArtifactCodec.Encode(changed);
        OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Open(
            new OptimizerMemoryBoundedByteSource(descriptorBytes),
            new OptimizerMemoryBoundedByteSource(payloads.StateTensorPackBytes),
            oversizedLedger
        );

        // When: load authenticates the descriptor and contained declared extents
        _ = Assert.Throws<OptimizerException>(() =>
            OptimizerStateCodec.Load(
                context.Bindings,
                sources,
                checked((ulong)descriptorBytes.Length),
                OptimizerStateArtifactCodec.Hash(descriptorBytes)
            )
        );

        // Then: configuration-derived admission refuses before any ledger transfer or hash pass
        Assert.Equal(0, oversizedLedger.OpenCount);
    }

    /// <summary>Verifies the fixed optimizer inventory requires its exact derived file size.</summary>
    [Fact]
    public void ShouldRefuseBeforeOpeningStateSourceWhenStateIdentityIsInexact()
    {
        // Given: a descriptor and source consistently declaring one byte below exact inventory
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        OptimizerStateArtifactPayloads payloads = context.Dump();
        OptimizerStateArtifact original = OptimizerStateCodecTestContext.Descriptor(payloads);
        CountingLedgerByteSource inexactState = new(original.StateTensorPack.ByteCount - 1UL);
        OptimizerStateArtifact changed = new(
            original.ConfigurationSha256,
            original.OptimizerStateCompatibility,
            original.OptimizerVariant,
            original.ParameterGenerationId,
            new PayloadIdentity(inexactState.ByteCount, original.StateTensorPack.Sha256),
            original.NeuronResetGenerationLedger
        );
        byte[] descriptorBytes = OptimizerStateArtifactCodec.Encode(changed);
        OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Open(
            new OptimizerMemoryBoundedByteSource(descriptorBytes),
            inexactState,
            new OptimizerMemoryBoundedByteSource(payloads.NeuronResetGenerationLedgerBytes)
        );

        // When: state admission derives its exact deterministic TensorPack extent
        _ = Assert.Throws<OptimizerException>(() =>
            OptimizerStateCodec.Load(
                context.Bindings,
                sources,
                checked((ulong)descriptorBytes.Length),
                OptimizerStateArtifactCodec.Hash(descriptorBytes)
            )
        );

        // Then: the mismatch is rejected without opening the hostile state member
        Assert.Equal(0, inexactState.OpenCount);
    }

    /// <summary>Verifies huge early-EOF state refuses before semantic sink construction.</summary>
    [Fact]
    public void ShouldAuthenticateBeforeSemanticAllocationWhenStateSourceIsHuge()
    {
        // Given: a lawful trillion-scalar plan and its truthful exact state-file declaration
        ModelConfiguration model = OptimizerStateRecordTestFixture.Model(
            inputWidth: 1_000_000,
            modelWidth: 1_000_000,
            intermediateWidth: 1,
            blockCount: 1,
            outputWidth: 1,
            outputBias: false
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerConfiguration configuration = new(
            OptimizerVariant.AdamW32,
            learningRate: 0.01,
            betaOne: 0.9,
            betaTwo: 0.99,
            optimizerEpsilon: 1.0E-8,
            weightDecay: 0.1,
            new OptimizerVariantPayload()
        );
        MutableCodecParameterSource parameters = new(plan, new string('1', 64));
        TensorPackResourceBudget budget = OptimizerStateResourceBudget.Derive(plan, OptimizerVariant.AdamW32);
        byte[] ledgerBytes = NeuronResetGenerationLedgerCodec.Encode(
            plan,
            NeuronResetGenerationLedger.CreateRoot(OptimizerStateCodecTestContext.InitializationSha256)
        );
        EarlyEndByteSource state = new(budget.MaximumFileByteCount);
        OptimizerStateArtifact descriptor = new(
            OptimizerStateCodecTestContext.ConfigurationSha256,
            OptimizerStateCompatibility.Derive(model, configuration, "fp32"),
            OptimizerVariant.AdamW32,
            parameters.GenerationId.Value,
            new PayloadIdentity(state.ByteCount, new string('2', 64)),
            PayloadIdentity.Create(ledgerBytes)
        );
        byte[] descriptorBytes = OptimizerStateArtifactCodec.Encode(descriptor);
        OptimizerStateCodecContext codecContext = new(
            plan,
            configuration,
            OptimizerStateCodecTestContext.ConfigurationSha256,
            parameters.GenerationId,
            OptimizerStateCompatibility.Derive(model, configuration, "fp32")
        );

        // When: the first constant-memory TensorPack authentication pass sees physical EOF
        using (
            OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Open(
                new OptimizerMemoryBoundedByteSource(descriptorBytes),
                state,
                new OptimizerMemoryBoundedByteSource(ledgerBytes)
            )
        )
        {
            _ = Assert.Throws<TensorPackFormatException>(() =>
                OptimizerStreamingAuthentication.LoadAuthenticated(
                    codecContext,
                    sources,
                    checked((ulong)descriptorBytes.Length),
                    OptimizerStateArtifactCodec.Hash(descriptorBytes)
                )
            );

            // Then: only one reader opens; no semantic sink allocation or second pass occurs
            Assert.Equal(1, state.OpenCount);
        }

        Assert.Equal(1, state.DisposeCount);
    }

    /// <summary>Verifies coordinate maxima are enforced by the bounded parser itself.</summary>
    [Fact]
    public void ShouldRefuseDuringCanonicalParseWhenLedgerCoordinateIsOutOfRange()
    {
        // Given: authenticated canonical-shaped bytes naming block one in a one-block plan
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        NeuronResetGenerationLedger valid = context.Candidate.NeuronResetGenerationLedger.Advance(
            context.ParameterPlan,
            [new NeuronCoordinate(0, 0)]
        );
        string text = Encoding.UTF8.GetString(NeuronResetGenerationLedgerCodec.Encode(context.ParameterPlan, valid));
        byte[] changed = Encoding.UTF8.GetBytes(
            text.Replace("\"block_number\":\"0\"", "\"block_number\":\"1\"", StringComparison.Ordinal)
        );
        using MemoryStream source = new(changed, writable: false);

        // When: the direct parser reads the first coordinate under plan-derived bounds
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            ResetLedgerStreamingCodec.Read(
                context.ParameterPlan,
                source,
                checked((ulong)changed.Length),
                NeuronResetGenerationLedgerCodec.Hash(changed)
            )
        );

        // Then: coordinate admission fails in canonical parsing, not deferred ledger validation
        Assert.Contains("exact canonical", error.Message, StringComparison.Ordinal);
    }

    private sealed class CountingLedgerByteSource(ulong byteCount) : IOptimizerBoundedByteSource
    {
        public ulong ByteCount { get; } = byteCount;

        internal int OpenCount { get; private set; }

        public Stream OpenSource()
        {
            OpenCount++;
            throw new IOException("Oversized ledger source must not be opened.");
        }
    }

    private sealed class EarlyEndByteSource(ulong byteCount) : IOptimizerBoundedByteSource, IDisposable
    {
        public ulong ByteCount { get; } = byteCount;

        internal int DisposeCount { get; private set; }

        internal int OpenCount { get; private set; }

        public Stream OpenSource()
        {
            OpenCount++;
            return new MemoryStream();
        }

        public void Dispose()
        {
            DisposeCount++;
        }
    }
}
