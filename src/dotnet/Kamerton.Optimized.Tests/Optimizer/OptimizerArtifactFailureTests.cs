using System;
using System.IO;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.RunnerSupport;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>Verifies optimizer persistence refuses foreign members and releases private storage.</summary>
public sealed class WhenOptimizedOptimizerArtifactsRefuse
{
    /// <summary>Verifies malformed or foreign persisted members close all source leases.</summary>
    /// <param name="mutation">The persisted member or authority deliberately changed.</param>
    [Theory]
    [InlineData("variant", Label = "foreign-optimizer-variant")]
    [InlineData("generation", Label = "foreign-parameter-generation")]
    [InlineData("state-header", Label = "authenticated-malformed-tensorpack")]
    [InlineData("ledger-hash", Label = "ledger-byte-tamper")]
    [InlineData("descriptor-hash", Label = "descriptor-identity-mismatch")]
    public void ShouldPreserveCurrentStateAndReleaseSourcesWhenLoadRefuses(string mutation)
    {
        // Given: Three real persisted members with one foreign authority or malformed payload.
        (OptimizerStateBindings bindings, OptimizerStateAndLedger candidate) = Create();
        OptimizerStateArtifactPayloads original = OptimizerStateCodec.Dump(bindings, candidate);
        byte[] stateBytes = original.StateTensorPackBytes.ToArray();
        byte[] ledgerBytes = original.NeuronResetGenerationLedgerBytes.ToArray();
        PayloadIdentity ledgerIdentity = PayloadIdentity.Create(ledgerBytes);
        if (mutation == "state-header")
        {
            stateBytes[0] ^= 1;
        }
        if (mutation == "ledger-hash")
        {
            ledgerBytes[^1] ^= 1;
        }
        OptimizerStateArtifact descriptor = new(
            bindings.ConfigurationSha256,
            mutation == "variant"
                ? OptimizerStateCompatibility.Derive(
                    OptimizerFacadeTestContext.Model(),
                    OptimizerFacadeTestContext.HybridOptimizer(),
                    "fp32"
                )
                : bindings.Compatibility,
            mutation == "variant" ? OptimizerVariant.HybridBlockwiseAdamW8Bit : OptimizerVariant.AdamW32,
            mutation == "generation"
                ? OptimizerFacadeTestContext.NextGeneration
                : bindings.ParameterSource.GenerationId.Value,
            PayloadIdentity.Create(stateBytes),
            ledgerIdentity
        );
        byte[] descriptorBytes = OptimizerStateArtifactCodec.Encode(descriptor);
        TrackingSource state = new(new OptimizerMemoryBoundedByteSource(stateBytes));
        TrackingSource ledger = new(new OptimizerMemoryBoundedByteSource(ledgerBytes));
        OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Open(
            new OptimizerMemoryBoundedByteSource(descriptorBytes),
            state,
            ledger
        );

        // When: The bounded codec authenticates the complete adoption boundary.
        Exception? error = Record.Exception(() =>
            OptimizerStateCodec.Load(
                bindings,
                sources,
                (ulong)descriptorBytes.Length,
                mutation == "descriptor-hash"
                    ? OptimizerFacadeTestContext.ActionSha256
                    : OptimizerStateArtifactCodec.Hash(descriptorBytes)
            )
        );
        Assert.IsType(
            mutation == "variant" ? typeof(OptimizerConfigurationException) : typeof(OptimizerException),
            error
        );

        // Then: Both leases close and the original candidate remains independently persistable.
        Assert.Equal(1, state.DisposeCount);
        Assert.Equal(1, ledger.DisposeCount);
        Assert.Equal(
            original.StateTensorPackBytes.ToArray(),
            OptimizerStateCodec.Dump(bindings, candidate).StateTensorPackBytes.ToArray()
        );
        Assert.Equal(0UL, candidate.OptimizerState.CohortAges.UpdateCount);
        if (mutation == "state-header")
        {
            Assert.IsType<TensorPackFormatException>(error.InnerException);
        }
    }

    /// <summary>Verifies a foreign candidate refuses before any completed artifact escapes.</summary>
    /// <param name="foreignVariant">Whether the mismatch is variant rather than generation.</param>
    [Theory]
    [InlineData(false, Label = "foreign-generation")]
    [InlineData(true, Label = "foreign-variant")]
    public void ShouldAbortPrivateStageWhenCandidateAuthorityIsForeign(bool foreignVariant)
    {
        // Given: A valid live binding and a separately valid optimizer state from another authority.
        (OptimizerStateBindings bindings, OptimizerStateAndLedger current) = Create();
        OptimizerState foreign = OptimizerStateFactory.Create(
            foreignVariant ? OptimizerFacadeTestContext.HybridOptimizer() : bindings.OptimizerConfiguration,
            bindings.ParameterPlan,
            foreignVariant
                ? bindings.ParameterSource
                : new OptimizerTestParameterSource(
                    bindings.ParameterPlan,
                    OptimizerFacadeTestContext.NextGeneration,
                    1.0F
                )
        );
        using RunnerOptimizerArtifactStageSet stage = new();

        // When: Dump authenticates the candidate against current parameters and configuration.
        Assert.Throws<OptimizerException>(() =>
            OptimizerStateCodec.Dump(
                bindings,
                new OptimizerStateAndLedger(
                    foreign,
                    current.NeuronResetGenerationLedger,
                    OptimizerFacadeTestContext.ConfigurationSha256
                ),
                stage
            )
        );

        // Then: Private storage is removed and the existing state retains its original authority.
        Assert.False(Directory.Exists(stage.StagingDirectory));
        Assert.Equal(bindings.ParameterSource.GenerationId, current.OptimizerState.ParameterGenerationId);
        Assert.Equal(OptimizerVariant.AdamW32, current.OptimizerState.OptimizerVariant);
    }

    private static (OptimizerStateBindings Bindings, OptimizerStateAndLedger Candidate) Create()
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(OptimizerFacadeTestContext.Model());
        OptimizerConfiguration optimizer = OptimizerFacadeTestContext.Optimizer();
        OptimizerTestParameterSource source = new(plan, OptimizerFacadeTestContext.InitialGeneration, 1.0F);
        return (
            new OptimizerStateBindings(plan, optimizer, OptimizerFacadeTestContext.ConfigurationSha256, source, "fp32"),
            new OptimizerStateAndLedger(
                OptimizerStateFactory.Create(optimizer, plan, source),
                NeuronResetGenerationLedger.CreateRoot(OptimizerFacadeTestContext.InitializationSha256),
                OptimizerFacadeTestContext.ConfigurationSha256
            )
        );
    }

    private sealed class TrackingSource(IOptimizerOwnedBoundedByteSource inner) : IOptimizerOwnedBoundedByteSource
    {
        public ulong ByteCount => inner.ByteCount;

        internal int DisposeCount { get; private set; }

        public Stream OpenSource()
        {
            return inner.OpenSource();
        }

        public void Dispose()
        {
            DisposeCount++;
            inner.Dispose();
        }
    }
}
