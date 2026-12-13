using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Runner.Operation;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Optimizer;
using Kamerton.Educational.Tests.TrainingState;
using Xunit;

namespace Kamerton.Educational.Tests.EngineState;

/// <summary>Verifies private engine checkpoints and runner-owned atomic adoption.</summary>
public sealed class EngineStateOperationTests
{
    /// <summary>Proves dump/load are inverse and adoption invalidates the displaced cache.</summary>
    [Fact]
    public void ShouldAdoptOneCompleteSnapshotWhenOlderCheckpointIsLoaded()
    {
        // Given: An initial checkpoint and companions followed by a newer live training state.
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        EducationalTrainingSnapshot checkpointSnapshot = fixture.State.Snapshot;
        TrainingStateCheckpointFixture checkpoint = TrainingStateCheckpointTestData.Capture(fixture.State);
        EducationalTrainingSnapshot updated = fixture.State.ApplyOptimizer(
            TrainingStateTestData.CreateGradients(checkpointSnapshot.Parameters),
            OptimizerStepTestData.EmptyFreeze(fixture.Operation.Plan)
        );
        ActivationCache displacedCache = CreateLiveCache(fixture, updated, "checkpoint-displaced");

        // When: The runner authenticates engine bytes plus all staged companions before one swap.
        EducationalTrainingSnapshot adopted = RegisteredTrainingStateOperations.LoadState(
            TrainingStateCheckpointTestData.LoadRequest(fixture.State, checkpoint)
        );

        // Then: All checkpoint components move together, the old cache is terminal, and bytes invert.
        Assert.Same(adopted, fixture.State.Snapshot);
        Assert.NotSame(updated, adopted);
        Assert.Equal(checkpointSnapshot.Parameters.ParameterGenerationId, adopted.Parameters.ParameterGenerationId);
        Assert.Equal(checkpointSnapshot.OptimizerState.OptimizerVariant, adopted.OptimizerState.OptimizerVariant);
        Assert.Equal(checkpointSnapshot.GenerationLedgerPayload.ToArray(), adopted.GenerationLedgerPayload.ToArray());
        Assert.Throws<OperatorException>(() =>
            displacedCache.RequireLiveGeneration(updated.Parameters.ParameterGenerationId)
        );
        TrainingStateCheckpointFixture roundTrip = TrainingStateCheckpointTestData.Capture(fixture.State);
        Assert.Equal(checkpoint.ParameterBytes, roundTrip.ParameterBytes);
        Assert.Equal(checkpoint.Artifact.CompositeSha256, roundTrip.Artifact.CompositeSha256);
        Assert.Equal(
            checkpoint.OptimizerPayloads.DescriptorBytes.ToArray(),
            roundTrip.OptimizerPayloads.DescriptorBytes.ToArray()
        );
        Assert.Equal(
            checkpoint.OptimizerPayloads.StateTensorPackBytes.ToArray(),
            roundTrip.OptimizerPayloads.StateTensorPackBytes.ToArray()
        );
        Assert.Equal(
            checkpoint.OptimizerPayloads.NeuronResetGenerationLedgerBytes.ToArray(),
            roundTrip.OptimizerPayloads.NeuronResetGenerationLedgerBytes.ToArray()
        );
    }

    /// <summary>Proves same-generation adoption invalidates every privately registered cache.</summary>
    [Fact]
    public void ShouldInvalidateEveryCacheWhenSameGenerationCheckpointIsLoaded()
    {
        // Given: Two live caches from one generation plus a checkpoint of that same generation.
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        EducationalTrainingSnapshot checkpoint = fixture.State.Snapshot;
        TrainingStateCheckpointFixture artifact = TrainingStateCheckpointTestData.Capture(fixture.State);
        ActivationCache first = CreateLiveCache(fixture, checkpoint, "same-generation-first");
        ActivationCache second = CreateLiveCache(fixture, checkpoint, "same-generation-second");
        first.RequireLiveGeneration(checkpoint.Parameters.ParameterGenerationId);
        second.RequireLiveGeneration(checkpoint.Parameters.ParameterGenerationId);
        OperationContract<EducationalTrainingStateLoadRequest, EducationalTrainingSnapshot> contract =
            EducationalOperationContractRegistry.Get<EducationalTrainingStateLoadRequest, EducationalTrainingSnapshot>(
                new("engine", "load_state")
            );

        // When: The registered operation verifies and adopts the complete checkpoint state.
        EducationalTrainingSnapshot adopted = contract.Invoke(
            TrainingStateCheckpointTestData.LoadRequest(fixture.State, artifact)
        );

        // Then: Identity equality cannot preserve any lease issued before the adoption epoch.
        Assert.Equal(checkpoint.Parameters.ParameterGenerationId, adopted.Parameters.ParameterGenerationId);
        Assert.Throws<OperatorException>(() => first.RequireLiveGeneration(adopted.Parameters.ParameterGenerationId));
        Assert.Throws<OperatorException>(() => second.RequireLiveGeneration(adopted.Parameters.ParameterGenerationId));
    }

    /// <summary>Proves a forward begun from a displaced registry cannot publish after closure.</summary>
    [Fact]
    public void ShouldRefuseCachePublicationWhenSourceRegistryWasClosedByLoad()
    {
        // Given: A compute registry borrowed before a same-generation checkpoint adoption.
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        EducationalTrainingSnapshot checkpoint = fixture.State.Snapshot;
        TrainingStateCheckpointFixture artifact = TrainingStateCheckpointTestData.Capture(fixture.State);
        ComputeParameterRegistry displacedCompute = CreateComputeParameters(fixture, checkpoint);
        TensorView input = CreateInput(fixture);
        _ = RegisteredTrainingStateOperations.LoadState(
            TrainingStateCheckpointTestData.LoadRequest(fixture.State, artifact)
        );

        // When: A delayed forward reaches publication through the prior private registry.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            GraphForward.Execute(
                fixture.Operation.Configuration.ModelConfiguration,
                fixture.Operation.Configuration.WorkloadConfiguration!,
                displacedCompute,
                input,
                "closed-registry-publication",
                new ValidatedExecutionConfiguration(EducationalExecutionProfile.Fp32Diagnostic)
            )
        );

        // Then: Register-after-close is refused even though generation bytes are unchanged.
        Assert.Equal(OperatorException.StaleOrMissingCache, error.Code);
        Assert.Contains("invalidated", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Proves every independently staged companion failure preserves state and cache.</summary>
    [Theory]
    [InlineData("optimizer", Label = "optimizer")]
    [InlineData("ledger", Label = "ledger")]
    [InlineData("event", Label = "event")]
    public void ShouldPreserveSnapshotAndCacheWhenAnyCompanionIsInvalid(string invalidCompanion)
    {
        // Given: A live snapshot/cache, valid checkpoint bytes, and one invalid staged companion.
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        EducationalTrainingSnapshot initial = fixture.State.Snapshot;
        TrainingStateCheckpointFixture checkpoint = TrainingStateCheckpointTestData.Capture(fixture.State);
        (OptimizerStateArtifactPayloads optimizerPayloads, EducationalTrainingStateArtifact artifact) =
            InvalidCheckpoint(invalidCompanion, checkpoint);
        ActivationCache cache = CreateLiveCache(fixture, initial, "companion-refusal");

        // When: Full-snapshot authentication refuses the independently staged companion.
        Exception? error = Record.Exception(() =>
            RegisteredTrainingStateOperations.LoadState(
                TrainingStateCheckpointTestData.LoadRequest(
                    fixture.State,
                    checkpoint.ParameterBytes,
                    optimizerPayloads,
                    artifact
                )
            )
        );

        // Then: No component is swapped and the retained cache remains live and unconsumed.
        Assert.NotNull(error);
        Assert.True(error is OptimizerException or EngineStateException);
        Assert.Same(initial, fixture.State.Snapshot);
        Assert.Same(initial.Parameters, fixture.State.Snapshot.Parameters);
        Assert.Same(initial.OptimizerState, fixture.State.Snapshot.OptimizerState);
        Assert.Same(initial.GenerationLedger, fixture.State.Snapshot.GenerationLedger);
        cache.RequireLiveGeneration(initial.Parameters.ParameterGenerationId);
    }

    /// <summary>
    /// Proves authenticated parameter and optimizer members must declare the same persisted generation.
    /// </summary>
    [Fact]
    public void ShouldRefuseCandidateWhenDeclaredGenerationIsFalse()
    {
        // Given: Live state/cache and checkpoint bytes carrying a false declared generation.
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        EducationalTrainingSnapshot original = fixture.State.Snapshot;
        TrainingStateCheckpointFixture checkpoint = TrainingStateCheckpointTestData.Capture(fixture.State);
        ActivationCache cache = CreateLiveCache(fixture, original, "false-generation-refusal");
        EngineStateArtifact parameterArtifact = checkpoint.Artifact.ParameterArtifact;
        string wrongValue =
            parameterArtifact.ParameterGenerationId.Value == new string('0', 64)
                ? new string('1', 64)
                : new string('0', 64);
        EngineStateArtifact falseParameterArtifact = parameterArtifact with
        {
            ParameterGenerationId = ParameterGenerationId.Parse(wrongValue),
        };
        EducationalTrainingStateArtifact falseArtifact = EducationalTrainingStateArtifact.Create(
            falseParameterArtifact,
            checkpoint.Artifact.OptimizerDescriptor,
            checkpoint.Artifact.InitializationRecord,
            checkpoint.Artifact.LastResetEvent,
            checkpoint.Artifact.LastResetEventPayload,
            checkpoint.Artifact.LastResetEventSha256
        );

        OperationContract<EducationalTrainingStateLoadRequest, EducationalTrainingSnapshot> contract =
            EducationalOperationContractRegistry.Get<EducationalTrainingStateLoadRequest, EducationalTrainingSnapshot>(
                new("engine", "load_state")
            );

        // When: Registered whole-state load joins the exact persisted generation to the authenticated optimizer
        // descriptor.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            contract.Invoke(
                TrainingStateCheckpointTestData.LoadRequest(
                    fixture.State,
                    checkpoint.ParameterBytes,
                    checkpoint.OptimizerPayloads,
                    falseArtifact
                )
            )
        );

        // Then: False identity cannot cause adoption or invalidate a still-current cache.
        Assert.Contains(
            "Persisted optimizer state parameter generation mismatch",
            error.Message,
            StringComparison.Ordinal
        );
        Assert.Same(original, fixture.State.Snapshot);
        cache.RequireLiveGeneration(original.Parameters.ParameterGenerationId);
    }

    private static ActivationCache CreateLiveCache(
        TrainingStateFixture fixture,
        EducationalTrainingSnapshot snapshot,
        string batchIdentity
    )
    {
        ModelConfiguration configuration = fixture.Operation.Configuration.ModelConfiguration;
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);
        return GraphForward
            .Execute(
                configuration,
                fixture.Operation.Configuration.WorkloadConfiguration!,
                CreateComputeParameters(fixture, snapshot),
                CreateInput(fixture),
                batchIdentity,
                execution
            )
            .ActivationCache;
    }

    private static ComputeParameterRegistry CreateComputeParameters(
        TrainingStateFixture fixture,
        EducationalTrainingSnapshot snapshot
    )
    {
        return ComputeParameterRegistry.Create(
            fixture.Operation.Configuration.ModelConfiguration,
            snapshot.Parameters,
            new ValidatedExecutionConfiguration(EducationalExecutionProfile.Fp32Diagnostic),
            new Model(fixture.Operation.Configuration.ModelConfiguration, EducationalExecutionProfile.Fp32Diagnostic)
        );
    }

    private static TensorView CreateInput(TrainingStateFixture fixture)
    {
        ModelConfiguration configuration = fixture.Operation.Configuration.ModelConfiguration;
        return TensorView.AdmitContiguous(
            new float[
                checked(fixture.Operation.Configuration.WorkloadConfiguration!.BatchSize * configuration.InputWidth)
            ],
            new TensorShape([
                (ulong)fixture.Operation.Configuration.WorkloadConfiguration!.BatchSize,
                (ulong)configuration.InputWidth,
            ]),
            ElementDType.Binary32
        );
    }

    private static (
        OptimizerStateArtifactPayloads Payloads,
        EducationalTrainingStateArtifact Artifact
    ) InvalidCheckpoint(string invalidCompanion, TrainingStateCheckpointFixture checkpoint)
    {
        if (invalidCompanion is "optimizer" or "ledger")
        {
            return (
                TrainingStateCheckpointTestData.MutateOptimizerMember(checkpoint.OptimizerPayloads, invalidCompanion),
                checkpoint.Artifact
            );
        }

        if (invalidCompanion == "event")
        {
            EducationalTrainingStateArtifact invalidArtifact = new(
                checkpoint.Artifact.ParameterArtifact,
                checkpoint.Artifact.OptimizerDescriptor,
                checkpoint.Artifact.InitializationRecord,
                lastResetEvent: null,
                lastResetEventPayload: [1],
                lastResetEventSha256: null,
                checkpoint.Artifact.CompositeSha256
            );
            return (checkpoint.OptimizerPayloads, invalidArtifact);
        }

        throw new ArgumentOutOfRangeException(nameof(invalidCompanion));
    }
}
