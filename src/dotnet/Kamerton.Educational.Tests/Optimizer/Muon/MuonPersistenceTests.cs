using System;
using System.IO;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Optimizer.State;
using Kamerton.RunnerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Muon;

/// <summary>Buffered/streamed state persistence authenticates the same exact Muon inventory.</summary>
public sealed class MuonPersistenceTests
{
    /// <summary>All three artifacts round-trip through the actual bounded filesystem staging lifecycle.</summary>
    [Theory]
    [InlineData((int)OptimizerVariant.MuonHybrid32, Label = "muon32-stream")]
    [InlineData((int)OptimizerVariant.MuonHybridBlockwise8Bit, Label = "muon8-stream")]
    public void ShouldRetainEveryPayloadByteWhenMuonStateTraversesBufferedAndStreamedReaders(int variant)
    {
        // Given: nonfresh real momentum after an ordinary owner update, with exact current generation.
        ParameterShapePlan plan = MuonTestContext.Plan();
        OptimizerConfiguration optimizer = MuonTestContext.Configuration((OptimizerVariant)variant);
        (_, EducationalTrainingState owner) = MuonTestContext.Training((OptimizerVariant)variant);
        _ = owner.ApplyOptimizer(MuonTestContext.Gradients(owner.Snapshot.Parameters), MuonTestContext.Active(plan));
        OptimizerParameterSourceAdapter source = new(owner.Snapshot.Parameters);
        OptimizerState state = owner.Snapshot.OptimizerState;
        OptimizerStateBindings bindings = new(plan, optimizer, new string('c', 64), source, "fp32");
        OptimizerStateAndLedger candidate = new(state, owner.Snapshot.GenerationLedger, new string('c', 64));
        OptimizerStateArtifactPayloads buffered = OptimizerStateCodec.Dump(bindings, candidate);
        using RunnerOptimizerArtifactStageSet stage = new();
        // When: primary staged sources load and dump through the same production authentication.
        using OptimizerStateArtifactSources streams = OptimizerStateCodec.Dump(bindings, candidate, stage);
        OptimizerStateAndLedger loaded = OptimizerStateCodec.Load(
            bindings,
            streams,
            streams.DescriptorSource.ByteCount,
            OptimizerStateArtifactCodec.Hash(streams.DescriptorBytes)
        );
        OptimizerStateArtifactPayloads repeated = OptimizerStateCodec.Dump(bindings, loaded);
        // Then: descriptor, semantic payload and lineage bytes match, with no abandoned stage.
        Assert.Equal(buffered.DescriptorBytes.ToArray(), repeated.DescriptorBytes.ToArray());
        Assert.Equal(buffered.StateTensorPackBytes.ToArray(), repeated.StateTensorPackBytes.ToArray());
        Assert.Equal(
            buffered.NeuronResetGenerationLedgerBytes.ToArray(),
            repeated.NeuronResetGenerationLedgerBytes.ToArray()
        );
        Assert.Equal((OptimizerVariant)variant, loaded.OptimizerState.OptimizerVariant);
        Assert.Equal(candidate.SourceConfigurationSha256, loaded.SourceConfigurationSha256);
        Assert.False(Directory.Exists(stage.StagingDirectory));
    }

    /// <summary>
    /// Live momentum changes refuse before any state can be adopted, even with intact payload hashes.
    /// </summary>
    [Theory]
    [InlineData((int)OptimizerVariant.MuonHybrid32, Label = "muon32-momentum")]
    [InlineData((int)OptimizerVariant.MuonHybridBlockwise8Bit, Label = "muon8-momentum")]
    public void ShouldRetainSourceProvenanceWhenOnlyCompatiblePolicyChangesOnResume(int variant)
    {
        // Given: one exact persisted descriptor and complete owned payload set.
        ParameterShapePlan plan = MuonTestContext.Plan();
        MutableCodecParameterSource source = new(plan, new string('1', 64));
        OptimizerConfiguration optimizer = MuonTestContext.Configuration((OptimizerVariant)variant);
        OptimizerState state = OptimizerStateFactory.Create(optimizer, plan, source);
        OptimizerStateAndLedger candidate = new(
            state,
            NeuronResetGenerationLedger.CreateRoot(new string('a', 64)),
            new string('c', 64)
        );
        OptimizerStateArtifactPayloads payload = OptimizerStateCodec.Dump(
            new(plan, optimizer, new string('c', 64), source, "fp32"),
            candidate
        );
        // When: a permitted policy change loads, but a separately changed momentum then attempts admission.
        OptimizerStateBindings compatible = new(
            plan,
            MuonTestContext.Configuration((OptimizerVariant)variant, rate: 0.02),
            new string('d', 64),
            source,
            "fp32"
        );
        OptimizerStateAndLedger resumed = OptimizerStateCodec.Load(
            compatible,
            payload,
            (ulong)payload.DescriptorBytes.Length,
            OptimizerStateArtifactCodec.Hash(payload.DescriptorBytes)
        );
        OptimizerStateBindings incompatible = new(
            plan,
            MuonTestContext.Configuration((OptimizerVariant)variant, momentum: 0.25),
            new string('e', 64),
            source,
            "fp32"
        );
        OptimizerConfigurationException error = Assert.Throws<OptimizerConfigurationException>(() =>
            OptimizerStateCodec.Load(
                incompatible,
                payload,
                (ulong)payload.DescriptorBytes.Length,
                OptimizerStateArtifactCodec.Hash(payload.DescriptorBytes)
            )
        );
        // Then: source configuration provenance stays original and the exact momentum mismatch remains visible.
        Assert.Equal(new string('c', 64), resumed.SourceConfigurationSha256);
        Assert.Contains("momentum", error.Message, StringComparison.Ordinal);
        Assert.Equal(0UL, state.CohortAges.UpdateCount);
    }
}
