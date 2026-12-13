using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Tests.Tensor.View;
using Xunit;

namespace Kamerton.Educational.Tests.Graph;

/// <summary>
/// Selected native retention preserves one-run values, absent groups and the final raw-versus-metric distinction.
/// </summary>
public sealed class GraphDiagnosticSelectionTests
{
    /// <summary>Every implemented selection retains just that complete group in either native dtype.</summary>
    [Theory]
    [InlineData(1, false, false, Label = "fp32-gated")]
    [InlineData(2, false, false, Label = "fp32-aligned-layers")]
    [InlineData(4, false, false, Label = "fp32-output")]
    [InlineData(1, true, false, Label = "bf16-gated")]
    [InlineData(2, true, false, Label = "bf16-aligned-layers")]
    [InlineData(4, true, false, Label = "bf16-output")]
    [InlineData(8, false, false, Label = "fp32-mse-rows")]
    [InlineData(8, true, false, Label = "bf16-mse-rows")]
    [InlineData(8, false, true, Label = "fp32-cross-entropy-rows")]
    [InlineData(8, true, true, Label = "bf16-cross-entropy-rows")]
    public void ShouldRetainOnlySelectedSignalsWhenBackwardCapturesNativeEvidence(
        int selection,
        bool bfloat16,
        bool crossEntropy
    )
    {
        // Given: The existing nonzero two-block graph has distinct model width three and output width two.
        GraphDiagnosticCaptureFixture fixture = GraphDiagnosticCaptureTests.Create(
            crossEntropy ? LossIdentity.SoftmaxCrossEntropy : LossIdentity.MeanSquaredError,
            bfloat16: bfloat16
        );
        GraphForwardResult forward = GraphDiagnosticCaptureTests.Forward(fixture);
        GraphBackwardResult inspection = Backward(
            fixture,
            GraphDiagnosticCaptureTests.Forward(fixture),
            GraphDiagnosticCapture.NativeInspection
        );

        // When: A separate equivalent native backward retains only the requested group.
        GraphBackwardResult result = Backward(fixture, forward, (GraphDiagnosticCapture)selection);
        EducationalDiagnosticRuntimeEvidence evidence = Assert.IsType<EducationalDiagnosticRuntimeEvidence>(
            result.DiagnosticEvidence
        );

        // Then: The selected tensors equal actual native signals, with no extra retained group or numeric change.
        Assert.Same(forward.ActivationCache, evidence.ActivationCache);
        Assert.Same(result.GradientRegistry, evidence.ParameterGradients);
        Assert.Null(evidence.LayerActivationGradients);
        Assert.Null(evidence.NormalizationOutputGradients);
        Assert.Null(inspection.DiagnosticEvidence!.PerSampleLosses);
        Assert.Equal(selection == 8, evidence.PerSampleLosses is not null);
        Assert.Equal(selection == 1, evidence.GatedActivationGradients is not null);
        Assert.Equal(selection == 2, evidence.AlignedLayerActivationGradients is not null);
        Assert.Equal(selection == 4, evidence.OutputGradient is not null);
        if (selection == 8)
        {
            // This fixture has exactly one row, so its un-divided batch row loss equals its scalar loss.
            Assert.Equal(ElementDType.Binary32, evidence.PerSampleLosses!.ElementDType);
            Assert.Equal(new TensorShape([1]), evidence.PerSampleLosses.Shape);
            Assert.Equal(
                inspection.Loss.GetReadOnlyStorage<float>()[0],
                evidence.PerSampleLosses.GetReadOnlyStorage<float>()[0]
            );
        }
        else
        {
            RequireSelectedValues(selection, inspection.DiagnosticEvidence!, evidence);
        }
        TensorBitAssertions.Equal(inspection.Loss, result.Loss);
        TensorBitAssertions.Equal(inspection.InputGradient, result.InputGradient);
        for (int index = 0; index < result.GradientRegistry.Count; index++)
        {
            TensorBitAssertions.Equal(inspection.GradientRegistry[index].Tensor, result.GradientRegistry[index].Tensor);
        }

        OperatorException repeated = Assert.Throws<OperatorException>(() =>
            Backward(fixture, forward, (GraphDiagnosticCapture)selection)
        );
        Assert.Equal(OperatorException.StaleOrMissingCache, repeated.Code);
    }

    private static void RequireSelectedValues(
        int selection,
        EducationalDiagnosticRuntimeEvidence native,
        EducationalDiagnosticRuntimeEvidence selected
    )
    {
        if (selection == 4)
        {
            TensorBitAssertions.Equal(native.LayerActivationGradients![^1], selected.OutputGradient!);
            Assert.Equal(new TensorShape([1, 2]), selected.OutputGradient!.Shape);
            return;
        }

        IReadOnlyList<TensorView> tensors =
            selection == 1 ? selected.GatedActivationGradients! : selected.AlignedLayerActivationGradients!;
        int count = selection == 1 ? 2 : 3;
        Assert.Equal(count, tensors.Count);
        Assert.Throws<NotSupportedException>(() => ((IList<TensorView>)tensors)[0] = tensors[1]);
        for (int index = 0; index < count; index++)
        {
            TensorView expected =
                selection == 1 ? native.GatedActivationGradients![index]
                : index == 2 ? native.NormalizationOutputGradients![^1]
                : native.LayerActivationGradients![index];
            TensorBitAssertions.Equal(expected, tensors[index]);
            Assert.Equal(new TensorShape([1, (ulong)(selection == 1 ? 2 : 3)]), tensors[index].Shape);
        }
    }

    private static GraphBackwardResult Backward(
        GraphDiagnosticCaptureFixture fixture,
        GraphForwardResult forward,
        GraphDiagnosticCapture selection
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
            selection
        );
    }
}
