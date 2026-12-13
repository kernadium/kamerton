using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.Diagnostic;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Executions;
using Kamerton.Educational.Tests.Optimizer;
using Kamerton.Educational.Tests.Parameter.Registry;
using Kamerton.Educational.Tests.Tensor.View;
using Kamerton.Educational.Tests.TrainingState;
using Xunit;

namespace Kamerton.Educational.Tests.Graph;

/// <summary>Connects optional evidence from real backward execution to the existing diagnostic ports.</summary>
public sealed class GraphDiagnosticCaptureTests
{
    /// <summary>Proves both loss branches retain the actual derivatives and inherited final composite.</summary>
    [Theory]
    [InlineData(LossIdentity.MeanSquaredError, false, Label = "mse-bias-free")]
    [InlineData(LossIdentity.MeanSquaredError, true, Label = "mse-biased")]
    [InlineData(LossIdentity.SoftmaxCrossEntropy, false, Label = "cross-entropy-bias-free")]
    [InlineData(LossIdentity.SoftmaxCrossEntropy, true, Label = "cross-entropy-biased")]
    public void ShouldInspectActualBackwardSignalsWhenDiagnosticCaptureIsRequested(
        LossIdentity lossIdentity,
        bool outputBias
    )
    {
        // Given: Two residual blocks with model width three and output width two.
        GraphDiagnosticCaptureFixture fixture = Create(lossIdentity, outputBias);
        GraphForwardResult forward = Forward(fixture);

        // When: One ordinary backward pass retains its existing tensors for inspection.
        GraphBackwardResult result = Backward(fixture, forward, captureDiagnosticEvidence: true);
        EducationalDiagnosticRuntimeEvidence evidence = Assert.IsType<EducationalDiagnosticRuntimeEvidence>(
            result.DiagnosticEvidence
        );
        DiagnosticInspectionRequest request = EducationalDiagnosticSnapshotFactory.Capture(
            fixture.Configuration,
            fixture.State.Snapshot,
            evidence
        );
        DiagnosticInspection inspection = DiagnosticInspectionOperation.Inspect(request);

        // Then: Captured sources match the individual operator derivatives, with no invented losses.
        Assert.Same(forward.ActivationCache, evidence.ActivationCache);
        Assert.Same(result.GradientRegistry, evidence.ParameterGradients);
        Assert.Equal(forward.ActivationCache.BatchIdentity, evidence.BatchIdentity);
        Assert.Null(evidence.PerSampleLosses);
        Assert.False(request.EngineSnapshot.TryGetPerSampleLosses(out _));
        GraphDiagnosticCaptureAssertions.AssertSignalSources(fixture, forward.ActivationCache, evidence);
        Assert.True(
            request.EngineSnapshot.TryGetLayerSignal(
                2,
                DiagnosticLayerSignal.Activation,
                out DiagnosticNumericMatrix? activation
            )
        );
        Assert.True(
            request.EngineSnapshot.TryGetLayerSignal(
                2,
                DiagnosticLayerSignal.ActivationGradient,
                out DiagnosticNumericMatrix? gradient
            )
        );
        Assert.Equal(3, activation!.ColumnCount);
        Assert.Equal(2, gradient!.ColumnCount);
        DiagnosticMetric finalGradient = Assert.Single(inspection.Metrics, metric =>
            metric.SubjectId == new DiagnosticSubjectId(DiagnosticLevel.PerLayer, 2, null)
            && metric.Field.FieldId.Value == "diagnostics.raw.v1.per_layer.gradient_norm"
        );
        Assert.Equal(
            DiagnosticReductions.RootMeanSquare(gradient.Values),
            Assert.Single(finalGradient.RawNumbers!.Values).Number
        );
    }

    /// <summary>Proves native BF16 retention without using the separate FP32 inspection adapter.</summary>
    [Theory]
    [InlineData(LossIdentity.MeanSquaredError, false, Label = "bf16-mse-bias-free")]
    [InlineData(LossIdentity.MeanSquaredError, true, Label = "bf16-mse-biased")]
    [InlineData(LossIdentity.SoftmaxCrossEntropy, false, Label = "bf16-cross-entropy-bias-free")]
    [InlineData(LossIdentity.SoftmaxCrossEntropy, true, Label = "bf16-cross-entropy-biased")]
    public void ShouldRetainRmsNormOperandsWhenBfloat16DiagnosticCaptureIsRequested(
        LossIdentity lossIdentity,
        bool outputBias
    )
    {
        // Given: Two BF16 residual blocks with model width three and output width two.
        GraphDiagnosticCaptureFixture fixture = Create(lossIdentity, outputBias, bfloat16: true);
        GraphForwardResult forward = Forward(fixture);

        // When: Native backward retains its actual RMSNorm input derivatives.
        GraphBackwardResult result = Backward(fixture, forward, captureDiagnosticEvidence: true);
        EducationalDiagnosticRuntimeEvidence evidence = Assert.IsType<EducationalDiagnosticRuntimeEvidence>(
            result.DiagnosticEvidence
        );

        // Then: Block-ordered BF16 derivatives join the same cache and its FP32 inverse-RMS tensors.
        Assert.Same(forward.ActivationCache, evidence.ActivationCache);
        Assert.Same(result.GradientRegistry, evidence.ParameterGradients);
        GraphDiagnosticCaptureAssertions.AssertSignalSources(fixture, forward.ActivationCache, evidence);
    }

    /// <summary>Proves opting into retention does not change any ordinary numerical result.</summary>
    [Theory]
    [InlineData(LossIdentity.MeanSquaredError, false, Label = "fp32-mean-squared-error")]
    [InlineData(LossIdentity.SoftmaxCrossEntropy, false, Label = "fp32-softmax-cross-entropy")]
    [InlineData(LossIdentity.MeanSquaredError, true, Label = "bf16-mean-squared-error")]
    [InlineData(LossIdentity.SoftmaxCrossEntropy, true, Label = "bf16-softmax-cross-entropy")]
    public void ShouldPreserveResultBitsWhenDiagnosticCaptureIsToggled(LossIdentity lossIdentity, bool bfloat16)
    {
        // Given: Two fresh caches over exactly the same parameters, input, and target.
        GraphDiagnosticCaptureFixture fixture = Create(lossIdentity, bfloat16: bfloat16);
        GraphForwardResult ordinaryForward = Forward(fixture);
        GraphForwardResult capturedForward = Forward(fixture);

        // When: The first call uses the unchanged default and the second opts into retention.
        GraphBackwardResult ordinary = GraphBackward.Execute(
            fixture.Configuration.ModelConfiguration,
            fixture.Configuration.WorkloadConfiguration!,
            fixture.State.Snapshot.Parameters,
            fixture.Compute,
            ordinaryForward.ActivationCache,
            fixture.Target,
            "diagnostic-capture-batch",
            fixture.Execution
        );
        GraphBackwardResult captured = Backward(fixture, capturedForward, captureDiagnosticEvidence: true);

        // Then: Default execution has no diagnostic lists and every loss/gradient bit is identical.
        Assert.Null(ordinary.DiagnosticEvidence);
        Assert.NotNull(captured.DiagnosticEvidence);
        TensorBitAssertions.Equal(ordinary.Loss, captured.Loss);
        TensorBitAssertions.Equal(ordinary.InputGradient, captured.InputGradient);
        Assert.Equal(ordinary.GradientRegistry.Count, captured.GradientRegistry.Count);
        for (int parameterIndex = 0; parameterIndex < ordinary.GradientRegistry.Count; parameterIndex++)
        {
            Assert.Equal(
                ordinary.GradientRegistry[parameterIndex].Name,
                captured.GradientRegistry[parameterIndex].Name
            );
            TensorBitAssertions.Equal(
                ordinary.GradientRegistry[parameterIndex].Tensor,
                captured.GradientRegistry[parameterIndex].Tensor
            );
        }
    }

    /// <summary>Proves retention does not turn the consumed cache into reusable backward authority.</summary>
    [Theory]
    [InlineData(false, Label = "fp32-consumed-cache")]
    [InlineData(true, Label = "bf16-consumed-cache")]
    public void ShouldRefuseSecondBackwardWhenDiagnosticEvidenceRetainsTheConsumedCache(bool bfloat16)
    {
        // Given: One successfully captured backward result.
        GraphDiagnosticCaptureFixture fixture = Create(LossIdentity.MeanSquaredError, bfloat16: bfloat16);
        GraphForwardResult forward = Forward(fixture);
        GraphBackwardResult result = Backward(fixture, forward, captureDiagnosticEvidence: true);

        // When: A second backward tries to consume the retained cache again.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            Backward(fixture, forward, captureDiagnosticEvidence: true)
        );

        // Then: The ordinary one-use refusal remains, while native read-only evidence remains valid.
        Assert.Equal(OperatorException.StaleOrMissingCache, error.Code);
        EducationalDiagnosticRuntimeEvidence evidence = Assert.IsType<EducationalDiagnosticRuntimeEvidence>(
            result.DiagnosticEvidence
        );
        Assert.Same(forward.ActivationCache, evidence.ActivationCache);
        GraphDiagnosticCaptureAssertions.AssertSignalSources(fixture, forward.ActivationCache, evidence);
        if (!bfloat16)
        {
            Assert.NotEmpty(
                DiagnosticInspectionOperation
                    .Inspect(
                        EducationalDiagnosticSnapshotFactory.Capture(
                            fixture.Configuration,
                            fixture.State.Snapshot,
                            evidence
                        )
                    )
                    .Metrics
            );
        }
    }

    /// <summary>Proves old captures remain stable but cannot be relabeled with a later generation.</summary>
    [Fact]
    public void ShouldPreserveCapturedSnapshotWhenTrainingAdoptsALaterGeneration()
    {
        // Given: Real backward evidence and one additional unconsumed cache from the same generation.
        GraphDiagnosticCaptureFixture fixture = Create(LossIdentity.MeanSquaredError);
        EducationalTrainingSnapshot before = fixture.State.Snapshot;
        GraphBackwardResult result = Backward(fixture, Forward(fixture), captureDiagnosticEvidence: true);
        GraphForwardResult unused = Forward(fixture);
        DiagnosticInspectionRequest request = EducationalDiagnosticSnapshotFactory.Capture(
            fixture.Configuration,
            before,
            result.DiagnosticEvidence
        );
        DiagnosticInspection original = DiagnosticInspectionOperation.Inspect(request);

        // When: A real optimizer update replaces the generation and invalidates its caches.
        EducationalTrainingSnapshot after = fixture.State.ApplyOptimizer(
            result.GradientRegistry,
            OptimizerStepTestData.EmptyFreeze(ParameterShapePlan.Create(fixture.Configuration.ModelConfiguration))
        );

        // Then: Old evidence is stable and reusable for inspection, but never for new backward/state authority.
        Assert.NotEqual(before.Parameters.ParameterGenerationId, after.Parameters.ParameterGenerationId);
        Assert.Equal(
            original.InspectionIdentitySha256,
            DiagnosticInspectionOperation.Inspect(request).InspectionIdentitySha256
        );
        DiagnosticInspectionRequest recaptured = EducationalDiagnosticSnapshotFactory.Capture(
            fixture.Configuration,
            before,
            result.DiagnosticEvidence
        );
        Assert.Equal(request.EngineSnapshot.SnapshotIdentitySha256, recaptured.EngineSnapshot.SnapshotIdentitySha256);
        Assert.Equal(
            request.OptimizerSnapshot!.SnapshotIdentitySha256,
            recaptured.OptimizerSnapshot!.SnapshotIdentitySha256
        );
        DiagnosticException generationError = Assert.Throws<DiagnosticException>(() =>
            EducationalDiagnosticSnapshotFactory.Capture(fixture.Configuration, after, result.DiagnosticEvidence)
        );
        Assert.Contains("another graph generation", generationError.Message, StringComparison.Ordinal);
        OperatorException stale = Assert.Throws<OperatorException>(() =>
            GraphBackward.Execute(
                fixture.Configuration.ModelConfiguration,
                fixture.Configuration.WorkloadConfiguration!,
                before.Parameters,
                fixture.Compute,
                unused.ActivationCache,
                fixture.Target,
                "diagnostic-capture-batch",
                fixture.Execution,
                GraphDiagnosticCapture.NativeInspection
            )
        );
        Assert.Equal(OperatorException.StaleOrMissingCache, stale.Code);
    }

    internal static GraphDiagnosticCaptureFixture Create(
        LossIdentity lossIdentity,
        bool outputBias = true,
        bool bfloat16 = false
    )
    {
        AdmittedConfiguration template = TrainingStateTestData.Create().Operation.Configuration;
        ModelConfiguration model = new(2, 3, 2, 2, 2, outputBias, 1.0);
        template = EducationalExecutionTestContext.Configuration(model, template.OptimizerConfiguration!, bfloat16);
        ConfigurationRecord record = new(
            AdmittedConfiguration.ContractId,
            model,
            new WorkloadConfiguration(1, lossIdentity),
            template.OptimizerConfiguration,
            template.ExecutionConfiguration
        );
        byte[] payload = ConfigurationCodec.Serialize(record);
        AdmittedConfiguration configuration = AdmittedConfiguration.Admit(
            payload,
            payload.Length,
            ConfigurationCodec.ComputeSha256(payload)
        );
        ParameterRegistry parameters = ParameterRegistry.CreateInitial(
            model,
            ParameterRegistryTestData.Candidates(model).Candidates
        );
        EducationalTrainingState state = EducationalExecutionTestContext.State(configuration, parameters);
        ValidatedExecutionConfiguration execution = EducationalExecutionTestContext.Profile(bfloat16);
        TensorView target =
            lossIdentity == LossIdentity.MeanSquaredError
                ? EducationalGraphTestFixture.Binary32([0.5F, -0.5F], [1, 2])
                : EducationalGraphTestFixture.Unsigned32([0U], [1]);
        return new GraphDiagnosticCaptureFixture(
            configuration,
            state,
            ComputeParameterRegistry.Create(model, parameters, execution, new Model(model, execution.Profile)),
            execution,
            EducationalGraphTestFixture.Binary32([0.25F, 0.5F], [1, 2]),
            target
        );
    }

    internal static GraphForwardResult Forward(GraphDiagnosticCaptureFixture fixture)
    {
        return GraphForward.Execute(
            fixture.Configuration.ModelConfiguration,
            fixture.Configuration.WorkloadConfiguration!,
            fixture.Compute,
            fixture.Input,
            "diagnostic-capture-batch",
            fixture.Execution
        );
    }

    private static GraphBackwardResult Backward(
        GraphDiagnosticCaptureFixture fixture,
        GraphForwardResult forward,
        bool captureDiagnosticEvidence
    )
    {
        return GraphBackward.Execute(
            fixture.Configuration.ModelConfiguration,
            fixture.Configuration.WorkloadConfiguration!,
            fixture.State.Snapshot.Parameters,
            fixture.Compute,
            forward.ActivationCache,
            fixture.Target,
            "diagnostic-capture-batch",
            fixture.Execution,
            captureDiagnosticEvidence ? GraphDiagnosticCapture.NativeInspection : GraphDiagnosticCapture.None
        );
    }
}

internal sealed record GraphDiagnosticCaptureFixture(
    AdmittedConfiguration Configuration,
    EducationalTrainingState State,
    ComputeParameterRegistry Compute,
    ValidatedExecutionConfiguration Execution,
    TensorView Input,
    TensorView Target
);
