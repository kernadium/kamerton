using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Neurons.ResetOperations;
using Kamerton.Educational.Tests.Optimizer;
using Xunit;

namespace Kamerton.Educational.Tests.TrainingState;

/// <summary>Verifies runner-owned all-or-nothing training-state adoption.</summary>
public sealed class EducationalTrainingStateTests
{
    /// <summary>Verifies a complete optimizer candidate becomes the sole current snapshot.</summary>
    [Fact]
    public void ShouldAdoptCompleteSnapshotWhenOptimizerApplySucceeds()
    {
        // Given: A reset snapshot and gradients bound to its new parameter generation
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        EducationalTrainingSnapshot before = fixture.State.ResetNeurons(
            [new NeuronCoordinate(0, 1)],
            NeuronResetOperationTestData.ActionIdentity,
            NeuronResetOperationTestData.PolicyIdentity,
            new DeterministicNeuronResetMaterialProvider(fixture.Operation.Plan)
        );
        GradientRegistry gradients = TrainingStateTestData.CreateGradients(before.Parameters);
        ulong priorUpdateCount = before.OptimizerState.CohortAges.UpdateCount;

        // When: The runner composes and adopts one optimizer-step candidate
        EducationalTrainingSnapshot adopted = fixture.State.ApplyOptimizer(
            gradients,
            OptimizerStepTestData.EmptyFreeze(fixture.Operation.Plan)
        );

        // Then: Parameters and state advance together while reset lineage is preserved
        Assert.Same(adopted, fixture.State.Snapshot);
        Assert.NotSame(before, adopted);
        Assert.NotSame(before.Parameters, adopted.Parameters);
        Assert.Equal(
            adopted.Parameters.ParameterGenerationId.Value,
            adopted.OptimizerState.ParameterGenerationId.Value
        );
        Assert.Equal(priorUpdateCount + 1, adopted.OptimizerState.CohortAges.UpdateCount);
        Assert.Same(before.GenerationLedger, adopted.GenerationLedger);
        Assert.Equal(before.GenerationLedgerPayload.ToArray(), adopted.GenerationLedgerPayload.ToArray());
        Assert.Same(before.LastResetEvent, adopted.LastResetEvent);
        Assert.Equal(before.LastResetEventPayload.ToArray(), adopted.LastResetEventPayload.ToArray());
        Assert.Equal(before.LastResetEventSha256, adopted.LastResetEventSha256);
        Assert.Equal(priorUpdateCount, before.OptimizerState.CohortAges.UpdateCount);
    }

    /// <summary>Verifies a stale gradient refusal leaves the adopted snapshot untouched.</summary>
    [Fact]
    public void ShouldPreserveSnapshotWhenOptimizerGradientsAreStale()
    {
        // Given: Gradients for the initial generation after one newer generation was adopted
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        GradientRegistry staleGradients = TrainingStateTestData.CreateGradients(fixture.State.Snapshot.Parameters);
        _ = fixture.State.ApplyOptimizer(staleGradients, OptimizerStepTestData.EmptyFreeze(fixture.Operation.Plan));
        EducationalTrainingSnapshot current = fixture.State.Snapshot;

        // When: The runner refuses to apply those stale gradients again
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            fixture.State.ApplyOptimizer(staleGradients, OptimizerStepTestData.EmptyFreeze(fixture.Operation.Plan))
        );

        // Then: No parameter, optimizer, ledger, or event candidate is adopted
        Assert.Contains("current parameter generation", error.Message, StringComparison.Ordinal);
        Assert.Same(current, fixture.State.Snapshot);
        Assert.Equal(
            current.Parameters.ParameterGenerationId.Value,
            fixture.State.Snapshot.OptimizerState.ParameterGenerationId.Value
        );
    }

    /// <summary>Verifies reset adoption accepts a separately materialized equal request echo.</summary>
    [Fact]
    public void ShouldAdoptCompleteSnapshotWhenNeuronResetSucceeds()
    {
        // Given: A complete training snapshot and a provider that rebuilds an equal request echo
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        EducationalTrainingSnapshot before = fixture.State.Snapshot;
        RehydratingResetMaterialProvider provider = new(fixture.Operation.Plan, changeEchoSelection: false);

        // When: The runner composes and adopts one complete neuron-reset candidate
        EducationalTrainingSnapshot adopted = fixture.State.ResetNeurons(
            [new NeuronCoordinate(0, 1)],
            NeuronResetOperationTestData.ActionIdentity,
            NeuronResetOperationTestData.PolicyIdentity,
            provider
        );

        // Then: Parameters, state, ledger, and event advance as one authenticated snapshot
        Assert.Same(adopted, fixture.State.Snapshot);
        Assert.NotSame(before, adopted);
        Assert.NotEqual(before.Parameters.ParameterGenerationId, adopted.Parameters.ParameterGenerationId);
        Assert.Equal(
            adopted.Parameters.ParameterGenerationId.Value,
            adopted.OptimizerState.ParameterGenerationId.Value
        );
        Assert.Equal(before.OptimizerState.CohortAges.UpdateCount, adopted.OptimizerState.CohortAges.UpdateCount);
        NeuronResetGenerationEntry entry = Assert.Single(adopted.GenerationLedger.NeuronResetGenerationEntries);
        Assert.Equal(1, entry.NeuronResetGeneration);
        NeuronResetEvent resetEvent = Assert.IsType<NeuronResetEvent>(adopted.LastResetEvent);
        Assert.Equal(before.Parameters.ParameterGenerationId.Value, resetEvent.PreParameterGenerationId);
        Assert.Equal(adopted.Parameters.ParameterGenerationId.Value, resetEvent.PostParameterGenerationId);
        Assert.Equal(
            NeuronResetGenerationLedgerCodec.Hash(adopted.GenerationLedgerPayload),
            adopted.GenerationLedgerSha256
        );
        Assert.Equal(NeuronResetEventCodec.Hash(adopted.LastResetEventPayload), adopted.LastResetEventSha256);
        Assert.NotSame(provider.ObservedRequest, provider.EchoedRequest);
        Assert.Equal(provider.ObservedRequest, provider.EchoedRequest);
        Assert.Equal(provider.ObservedRequest!.GetHashCode(), provider.EchoedRequest!.GetHashCode());
    }

    /// <summary>Verifies an inexact provider echo refuses without changing current state.</summary>
    [Fact]
    public void ShouldPreserveSnapshotWhenNeuronResetEchoIsInexact()
    {
        // Given: A provider that changes one selection only in its reconstructed request echo
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        EducationalTrainingSnapshot before = fixture.State.Snapshot;
        RehydratingResetMaterialProvider provider = new(fixture.Operation.Plan, changeEchoSelection: true);

        // When: Reset-material authentication compares the provider echo by value
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            fixture.State.ResetNeurons(
                [new NeuronCoordinate(0, 1)],
                NeuronResetOperationTestData.ActionIdentity,
                NeuronResetOperationTestData.PolicyIdentity,
                provider
            )
        );

        // Then: The inexact echo is explicit and the prior complete snapshot remains current
        Assert.Contains("exact request", error.Message, StringComparison.Ordinal);
        Assert.NotEqual(provider.ObservedRequest, provider.EchoedRequest);
        Assert.Same(before, fixture.State.Snapshot);
        Assert.Null(fixture.State.Snapshot.LastResetEvent);
    }
}

internal static class TrainingStateTestData
{
    internal static TrainingStateFixture Create()
    {
        NeuronResetOperationFixture operation = NeuronResetOperationTestData.Create(
            OptimizerVariant.AdamW32,
            modelDim: 2,
            intermediateDim: 3,
            coordinates: [new NeuronCoordinate(0, 1)],
            seedPriorFirstGeneration: false
        );
        NeuronResetGenerationLedger ledger = NeuronResetGenerationLedgerCodec.Decode(
            operation.Plan,
            operation.InitialLedgerPayload
        );
        EducationalTrainingState state = new(
            operation.Configuration,
            operation.Parameters,
            operation.State,
            ledger,
            operation.InitializationRecord
        );
        return new TrainingStateFixture(operation, state);
    }

    internal static GradientRegistry CreateGradients(ParameterRegistry parameters)
    {
        return SparseGradientTestData.FirstParameter(parameters, 0, 0.5F);
    }
}

internal sealed record TrainingStateFixture(NeuronResetOperationFixture Operation, EducationalTrainingState State);

internal sealed class RehydratingResetMaterialProvider : INeuronResetMaterialProvider
{
    private readonly bool changeEchoSelection;
    private readonly DeterministicNeuronResetMaterialProvider inner;

    internal RehydratingResetMaterialProvider(ParameterShapePlan parameterPlan, bool changeEchoSelection)
    {
        inner = new DeterministicNeuronResetMaterialProvider(parameterPlan);
        this.changeEchoSelection = changeEchoSelection;
    }

    internal NeuronResetMaterialRequest? EchoedRequest { get; private set; }

    internal NeuronResetMaterialRequest? ObservedRequest { get; private set; }

    public NeuronResetMaterialResult Materialize(NeuronResetMaterialRequest request)
    {
        ObservedRequest = request;
        NeuronResetMaterialResult result = inner.Materialize(request);
        NeuronResetSelection[] selections = CopySelections(request.Selections);
        if (changeEchoSelection)
        {
            NeuronResetSelection selection = selections[0];
            selections[0] = new NeuronResetSelection(
                selection.BlockNumber,
                selection.IntermediateIndex,
                selection.UpdateCohortOrdinal,
                checked(selection.ResetGeneration + 1)
            );
        }

        EchoedRequest = new NeuronResetMaterialRequest(
            request.ConfigurationIdentity,
            request.ConfigurationSha256,
            OptimizerParameterGenerationId.Parse(request.CurrentParameterGenerationId.Value),
            request.ParameterSeedIdentity,
            request.InitializationLineageIdentitySha256,
            selections,
            request.PrngSemanticsId
        );
        return new NeuronResetMaterialResult(
            EchoedRequest,
            result.ProviderIdentity,
            result.SeedIdentity,
            result.RouteIdentity,
            result.InitializationLineageIdentitySha256,
            result.Slices
        );
    }

    private static NeuronResetSelection[] CopySelections(IReadOnlyList<NeuronResetSelection> source)
    {
        NeuronResetSelection[] selections = new NeuronResetSelection[source.Count];
        for (int index = 0; index < selections.Length; index++)
        {
            NeuronResetSelection selection = source[index];
            selections[index] = new NeuronResetSelection(
                selection.BlockNumber,
                selection.IntermediateIndex,
                selection.UpdateCohortOrdinal,
                selection.ResetGeneration
            );
        }

        return selections;
    }
}
