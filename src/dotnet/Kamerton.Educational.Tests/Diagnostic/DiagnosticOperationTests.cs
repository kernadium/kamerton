using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Diagnostics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Runner.CompletedReset;
using Kamerton.Educational.Runner.Diagnostic;
using Kamerton.Educational.Runner.Neurons;
using Kamerton.Educational.Runner.Strict;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Graph;
using Kamerton.Educational.Tests.Neurons.ResetOperations;
using Kamerton.Educational.Tests.Optimizer;
using Kamerton.Educational.Tests.TrainingState;
using Xunit;
using static Kamerton.Educational.Tests.Diagnostic.DiagnosticOperationTestData;

namespace Kamerton.Educational.Tests.Diagnostic;

/// <summary>Verifies substantive raw reductions, advisory planning, and reset validation.</summary>
public sealed class DiagnosticOperationTests
{
    /// <summary>Proves production snapshots drive every available formula with exact components.</summary>
    [Fact]
    public void ShouldGenerateTypedCompleteCellsWhenRuntimeEvidenceIsInspected()
    {
        // Given: One production training snapshot plus raw activation, gradient, and loss evidence.
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        EducationalDiagnosticRuntimeEvidence evidence = RuntimeEvidence(fixture);
        DiagnosticInspectionRequest request = EducationalDiagnosticSnapshotFactory.Capture(
            fixture.Operation.Configuration,
            fixture.State.Snapshot,
            evidence
        );

        // When: Diagnostics executes its registered reductions over read-only snapshot ports.
        DiagnosticInspection inspection = DiagnosticInspectionOperation.Inspect(request);

        // Then: Two layer entries (one block plus final) and all registry cells are complete.
        Assert.Equal(70, inspection.Metrics.Count);
        Assert.Equal(
            12,
            inspection
                .Metrics.Select(metric => metric.SubjectId.CanonicalIdentity)
                .Distinct(StringComparer.Ordinal)
                .Count()
        );
        Assert.Equal(
            19,
            inspection.Metrics.Select(metric => metric.Field.FieldId.Value).Distinct(StringComparer.Ordinal).Count()
        );
        DiagnosticMetric activation = Assert.Single(inspection.Metrics, metric =>
            metric.SubjectId == new DiagnosticSubjectId(DiagnosticLevel.PerNeuron, 0, 0)
            && metric.Field.FieldId.Value.EndsWith("activation_statistics", StringComparison.Ordinal)
        );
        Assert.Equal(
            ["activation_mean", "activation_std", "activation_min", "activation_max"],
            [.. activation.Field.Components.Select(component => component.Identity)]
        );
        Assert.Equal(4, activation.RawNumbers!.Values.Count);
        Assert.All(activation.RawNumbers.Values, value =>
            Assert.Equal(DiagnosticNumericKind.FiniteNumber, value.NumericKind)
        );
        DiagnosticMetric gate = Assert.Single(inspection.Metrics, metric =>
            metric.SubjectId == new DiagnosticSubjectId(DiagnosticLevel.PerNeuron, 0, 0)
            && metric.Field.FieldId.Value.EndsWith("gate_open_rate", StringComparison.Ordinal)
        );
        Assert.Equal(2, gate.RawNumbers!.Values.Count);
        Assert.All(
            inspection.Metrics.Where(metric =>
                metric.Field.FieldId.Value.EndsWith("quantization_error", StringComparison.Ordinal)
            ),
            metric => Assert.Equal(DiagnosticEvidenceDisposition.NoEvidence, metric.Disposition)
        );
        Assert.Equal(
            ["per_layer:0", "per_layer:1"],
            [
                .. inspection
                    .Metrics.Where(metric => metric.SubjectId.Level == DiagnosticLevel.PerLayer)
                    .Select(metric => metric.SubjectId.CanonicalIdentity)
                    .Distinct(StringComparer.Ordinal),
            ]
        );
    }

    /// <summary>Proves raw runtime tensors cannot cross dispatcher batch identities.</summary>
    [Fact]
    public void ShouldRefuseRuntimeEvidenceWhenDispatcherBatchIdentityDiffers()
    {
        // Given: Activation evidence for one batch paired with another dispatcher identity.
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        EducationalDiagnosticRuntimeEvidence evidence = RuntimeEvidence(fixture) with
        {
            BatchIdentity = BatchIdentity.Parse("other-diagnostic-batch"),
        };

        // When: Snapshot capture authenticates the grouped runtime evidence.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            EducationalDiagnosticSnapshotFactory.Capture(
                fixture.Operation.Configuration,
                fixture.State.Snapshot,
                evidence
            )
        );

        // Then: Shapes alone cannot relabel signals from another dispatched batch.
        Assert.Contains("dispatcher batch", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Proves new native derivatives cannot be detached from their matching cache.</summary>
    [Theory]
    [InlineData("normalization", Label = "native-normalization")]
    [InlineData("aligned-layer", Label = "aligned-final-layer")]
    [InlineData("output", Label = "output-gradient")]
    public void ShouldRefuseBackwardGradientsWhenMatchingActivationSnapshotIsAbsent(string signal)
    {
        // Given: Only one native derivative signal, without any activation cache.
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        TensorView tensor = EducationalGraphTestFixture.Binary32([0.25F, 0.5F], [1, 2]);
        EducationalDiagnosticRuntimeEvidence evidence = new(
            BatchIdentity.Parse("orphaned-normalization-gradient"),
            null,
            null,
            null,
            null,
            null,
            signal == "normalization" ? [tensor] : null,
            signal == "aligned-layer" ? [tensor] : null,
            signal == "output" ? tensor : null
        );

        // When: The existing diagnostic adapter authenticates the grouped evidence.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            EducationalDiagnosticSnapshotFactory.Capture(
                fixture.Operation.Configuration,
                fixture.State.Snapshot,
                evidence
            )
        );

        // Then: The newly retained derivative cannot bypass the matching-cache invariant.
        Assert.Contains("matching activation snapshot", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Proves weight subjects use consecutive 256-element matrix blocks.</summary>
    [Fact]
    public void ShouldRetainFinalPartialWeightBlockWhenMatrixExceedsTwoHundredFiftySixElements()
    {
        // Given: A graph whose input projection contains 400 row-major elements.
        NeuronResetOperationFixture fixture = NeuronResetOperationTestData.Create(
            OptimizerVariant.AdamW32,
            modelDim: 20,
            intermediateDim: 20,
            coordinates: [new NeuronCoordinate(0, 1)]
        );

        // When: The diagnostic roster is derived from its exact parameter shapes.
        IReadOnlyList<DiagnosticSubjectId> subjects = DiagnosticSubjectRegistry.Create(
            fixture.Configuration.ModelConfiguration,
            out ParameterShapePlan plan
        );
        DiagnosticSubjectId[] inputBlocks =
        [
            .. subjects.Where(subject =>
                subject.Level == DiagnosticLevel.PerWeightBlock && subject.PrimaryOrdinal == 0
            ),
        ];

        // Then: The matrix owns a full block and its 144-element final partial block.
        Assert.Equal(2, inputBlocks.Length);
        Assert.Equal(new WeightBlockRange(0, 256), DiagnosticSubjectRegistry.GetWeightBlockRange(plan[0], 0));
        Assert.Equal(new WeightBlockRange(256, 144), DiagnosticSubjectRegistry.GetWeightBlockRange(plan[0], 1));
    }

    /// <summary>Proves inspection refuses mixed engine and optimizer generations.</summary>
    [Fact]
    public void ShouldRefuseInspectionWhenReadOnlySnapshotsComeFromDifferentGenerations()
    {
        // Given: Engine evidence from one generation and optimizer evidence from its successor.
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        DiagnosticInspectionRequest before = EducationalDiagnosticSnapshotFactory.Capture(
            fixture.Operation.Configuration,
            fixture.State.Snapshot
        );
        _ = fixture.State.ApplyOptimizer(
            TrainingStateTestData.CreateGradients(fixture.State.Snapshot.Parameters),
            OptimizerStepTestData.EmptyFreeze(fixture.Operation.Plan)
        );
        DiagnosticInspectionRequest after = EducationalDiagnosticSnapshotFactory.Capture(
            fixture.Operation.Configuration,
            fixture.State.Snapshot
        );
        DiagnosticInspectionRequest mixed = new(before.Configuration, before.EngineSnapshot, after.OptimizerSnapshot);

        // When: Inspect authenticates the shared generation before running any formula.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            DiagnosticInspectionOperation.Inspect(mixed)
        );

        // Then: Cross-generation observations cannot masquerade as one inspection.
        Assert.Contains("one generation", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Proves advisory output binds the canonical inspection content identity.</summary>
    [Fact]
    public void ShouldSortAndBindSelectionsWhenExplicitPolicyProposesAResetPlan()
    {
        // Given: A substantive production inspection and an explicit unsorted caller policy.
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        DiagnosticInspection inspection = DiagnosticInspectionOperation.Inspect(
            EducationalDiagnosticSnapshotFactory.Capture(
                fixture.Operation.Configuration,
                fixture.State.Snapshot,
                RuntimeEvidence(fixture)
            )
        );
        FixedDiagnosticResetPolicy policy = new([new NeuronCoordinate(0, 2), new NeuronCoordinate(0, 0)]);

        // When: The advisory operation validates and canonicalizes policy output.
        DiagnosticResetPlan plan = DiagnosticResetPlanOperation.ProposeResetPlan(
            new DiagnosticResetPlanRequest(inspection, policy)
        );

        // Then: It binds actual inspection content and performs no reset transaction.
        Assert.True(plan.AdvisoryOnly);
        Assert.Equal(inspection.InspectionIdentitySha256, plan.InspectionIdentitySha256);
        Assert.Equal([0, 2], [.. plan.Selections.Select(selection => selection.IntermediateIndex)]);
        Assert.Equal(
            fixture.Operation.Parameters.ParameterGenerationId,
            fixture.State.Snapshot.Parameters.ParameterGenerationId
        );
    }

    /// <summary>Proves exact reset validation retains touched-block q8 and untouched-bit laws.</summary>
    [Fact]
    public void ShouldValidateEveryPostconditionWhenHybridResetCompletedExactly()
    {
        // Given: Hybrid q8 moments with an untouched off-encoder block and two reset slices.
        NeuronCoordinate[] coordinates = [new NeuronCoordinate(0, 0), new NeuronCoordinate(0, 5)];
        NeuronResetOperationFixture fixture = NeuronResetOperationTestData.Create(
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            modelDim: 64,
            intermediateDim: 64,
            coordinates,
            seedPriorFirstGeneration: false,
            seedOffEncoderImageQ8Block: true
        );
        EducationalTrainingState state = State(fixture);
        EducationalTrainingSnapshot before = state.Snapshot;
        EducationalTrainingSnapshot after = state.ResetNeurons(
            coordinates,
            NeuronResetOperationTestData.ActionIdentity,
            NeuronResetOperationTestData.PolicyIdentity,
            new NeuronResetMaterialProvider(
                fixture.Configuration,
                fixture.InitializationRecord,
                StrictNormalMathProviderAdmission.AssessExecutionEnvironment()
            )
        );
        _ = Assert.IsType<NeuronResetEvent>(after.LastResetEvent);

        // When: Validator replays deterministic material and every exact section-6 law.
        CompletedResetValidation receipt = CompletedResetValidationOperation.ValidateCompletedReset(
            EducationalCompletedResetValidation.CreateRequest(
                fixture.Configuration,
                Plan(fixture, coordinates),
                NeuronResetOperationTestData.ActionIdentity,
                before,
                after
            )
        );

        // Then: Both selections and the complete before/after/event identity are proven.
        Assert.Equal(2, receipt.ValidatedSelectionCount);
        Assert.Equal(before.Parameters.ParameterGenerationId.Value, receipt.PreParameterGenerationId);
        Assert.Equal(after.Parameters.ParameterGenerationId.Value, receipt.PostParameterGenerationId);
        Assert.Equal(after.LastResetEventSha256, receipt.ResetEventSha256);
    }

    /// <summary>Proves a self-consistent event may not claim an unchanged parameter generation.</summary>
    [Fact]
    public void ShouldRefuseCompletedResetWhenEventGenerationDoesNotChange()
    {
        // Given: A real completed reset with a forged event whose pre/post generation is unchanged.
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        EducationalTrainingSnapshot before = fixture.State.Snapshot;
        EducationalTrainingSnapshot after = fixture.State.ResetNeurons(
            [new NeuronCoordinate(0, 1)],
            NeuronResetOperationTestData.ActionIdentity,
            NeuronResetOperationTestData.PolicyIdentity,
            new NeuronResetMaterialProvider(
                fixture.Operation.Configuration,
                fixture.Operation.InitializationRecord,
                StrictNormalMathProviderAdmission.AssessExecutionEnvironment()
            )
        );
        NeuronResetEvent valid = Assert.IsType<NeuronResetEvent>(after.LastResetEvent);
        NeuronResetEvent forged = new(
            valid.ActionIdentitySha256,
            valid.InitializationEventIdentitySha256,
            valid.PolicyIdentitySha256,
            valid.ParameterSeed,
            valid.OptimizerVariant,
            valid.SelectedSlices,
            valid.PreParameterGenerationId,
            valid.PreParameterGenerationId,
            valid.PreNeuronResetGenerationLedgerSha256,
            valid.PostNeuronResetGenerationLedgerSha256
        );
        byte[] forgedPayload = NeuronResetEventCodec.Encode(forged);
        EducationalTrainingSnapshot forgedAfter = EducationalTrainingSnapshot.CreateAuthenticated(
            fixture.Operation.Plan,
            fixture.Operation.Optimizer,
            after.Parameters,
            after.OptimizerState,
            after.InitializationRecord,
            after.SourceConfigurationSha256,
            after.GenerationLedger,
            after.GenerationLedgerPayload,
            after.GenerationLedgerSha256,
            forged,
            forgedPayload,
            NeuronResetEventCodec.Hash(forgedPayload)
        );

        // When: Completed-reset validation checks the direct generation-transition invariant.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            CompletedResetValidationOperation.ValidateCompletedReset(
                EducationalCompletedResetValidation.CreateRequest(
                    fixture.Operation.Configuration,
                    Plan(fixture.Operation, [new NeuronCoordinate(0, 1)]),
                    NeuronResetOperationTestData.ActionIdentity,
                    before,
                    forgedAfter
                )
            )
        );

        // Then: Equality is an explicit refusal independent of other forged event relationships.
        Assert.Equal(CompletedResetValidationRule.EventGenerationBinding, error.CompletedResetRule);
        Assert.Contains("must change", error.Message, StringComparison.Ordinal);
    }
}
