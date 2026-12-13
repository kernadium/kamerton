using System;
using System.Collections.Generic;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Tests.Executions;
using Kamerton.Educational.Tests.Graph;
using Xunit;

namespace Kamerton.Educational.Tests.Neurons;

/// <summary>
/// Pins every graph store, gradient and diagnostic capture against the original whole-layer traversal.
/// </summary>
public sealed class WhenTheEducationalModelUsesNeurons
{
    /// <summary>Compares the two styles without introducing another product execution strategy.</summary>
    [Theory]
    [InlineData(false, LossIdentity.MeanSquaredError, false, Label = "fp32-mse-bias-free")]
    [InlineData(false, LossIdentity.MeanSquaredError, true, Label = "fp32-mse-biased")]
    [InlineData(false, LossIdentity.SoftmaxCrossEntropy, false, Label = "fp32-ce-bias-free")]
    [InlineData(false, LossIdentity.SoftmaxCrossEntropy, true, Label = "fp32-ce-biased")]
    [InlineData(true, LossIdentity.MeanSquaredError, false, Label = "bf16-mse-bias-free")]
    [InlineData(true, LossIdentity.MeanSquaredError, true, Label = "bf16-mse-biased")]
    [InlineData(true, LossIdentity.SoftmaxCrossEntropy, false, Label = "bf16-ce-bias-free")]
    [InlineData(true, LossIdentity.SoftmaxCrossEntropy, true, Label = "bf16-ce-biased")]
    public void ShouldPreserveAllStoredBitsWhenTheCompleteGraphRunsNeuronByNeuron(
        bool bfloat16,
        LossIdentity lossIdentity,
        bool outputBias
    )
    {
        // Given: A deterministic asymmetric three-example, two-block graph with both heads/losses/profiles covered.
        ModelConfiguration configuration = new(3, 4, 5, 2, 3, outputBias, 0.125);
        ParameterRegistry master = NeuronGraphTestData.Parameters(configuration);
        ValidatedExecutionConfiguration execution = EducationalExecutionTestContext.Profile(bfloat16);
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            configuration,
            master,
            execution,
            new Model(configuration, execution.Profile)
        );
        WorkloadConfiguration workload = new(3, lossIdentity);
        TensorView input = EducationalGraphTestFixture.Binary32(
            [-0.6F, 0.1F, 0.9F, 0.5F, -0.25F, 0.8F, 0.2F, 0.75F, -0.45F],
            [3, 3]
        );
        TensorView target = Target(lossIdentity);

        // When: Original tensor orchestration and real neurons evaluate the same immutable generation.
        GraphForwardResult expectedForward = WholeLayerGraphForward.Execute(
            configuration,
            workload,
            compute,
            input,
            "neuron-equivalence",
            execution
        );
        GraphForwardResult actualForward = GraphForward.Execute(
            configuration,
            workload,
            compute,
            input,
            "neuron-equivalence",
            execution
        );
        const GraphDiagnosticCapture Capture =
            GraphDiagnosticCapture.NativeInspection
            | GraphDiagnosticCapture.GatedActivationGradients
            | GraphDiagnosticCapture.LayerActivationGradients
            | GraphDiagnosticCapture.OutputGradient
            | GraphDiagnosticCapture.PerSampleLosses;
        GraphBackwardResult expected = WholeLayerGraphBackward.Execute(
            configuration,
            workload,
            master,
            compute,
            expectedForward.ActivationCache,
            target,
            "neuron-equivalence",
            execution,
            Capture
        );
        GraphBackwardResult actual = GraphBackward.Execute(
            configuration,
            workload,
            master,
            compute,
            actualForward.ActivationCache,
            target,
            "neuron-equivalence",
            execution,
            Capture
        );

        // Then: Every logical stored activation, loss, input/parameter gradient and selected diagnostic is identical.
        NeuronGraphTestData.AssertCaches(expectedForward.ActivationCache, actualForward.ActivationCache);
        NeuronGraphTestData.AssertBits(expected.Loss, actual.Loss);
        NeuronGraphTestData.AssertBits(expected.InputGradient, actual.InputGradient);
        Assert.Equal(expected.GradientRegistry.Count, actual.GradientRegistry.Count);
        for (int parameterIndex = 0; parameterIndex < expected.GradientRegistry.Count; parameterIndex++)
        {
            Assert.Equal(expected.GradientRegistry[parameterIndex].Name, actual.GradientRegistry[parameterIndex].Name);
            NeuronGraphTestData.AssertBits(
                expected.GradientRegistry[parameterIndex].Tensor,
                actual.GradientRegistry[parameterIndex].Tensor
            );
        }

        NeuronGraphTestData.AssertDiagnostics(expected.DiagnosticEvidence!, actual.DiagnosticEvidence!);
    }

    /// <summary>Class indices for cross-entropy, otherwise an asymmetric three-by-three regression target.</summary>
    private static TensorView Target(LossIdentity lossIdentity)
    {
        return lossIdentity == LossIdentity.SoftmaxCrossEntropy
            ? EducationalGraphTestFixture.Unsigned32([0, 2, 1], [3])
            : EducationalGraphTestFixture.Binary32([0.2F, -0.5F, 0.7F, 0.1F, 0.8F, -0.2F, 0.5F, 0.4F, -0.7F], [3, 3]);
    }
}

internal static class NeuronGraphTestData
{
    internal static ParameterRegistry Parameters(ModelConfiguration configuration)
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration);
        Random random = new(173);
        Dictionary<string, TensorView> values = [with(StringComparer.Ordinal)];
        for (int parameterIndex = 0; parameterIndex < plan.Count; parameterIndex++)
        {
            ParameterShapeDescriptor descriptor = plan[parameterIndex];
            float[] elements = new float[(int)descriptor.Shape.ElementCount];
            for (int elementIndex = 0; elementIndex < elements.Length; elementIndex++)
            {
                elements[elementIndex] = (float)((random.NextDouble() * 1.5) - 0.75);
            }

            values.Add(
                descriptor.Name.CanonicalName,
                TensorView.AdmitContiguous(elements, descriptor.Shape, ElementDType.Binary32)
            );
        }

        return ParameterRegistry.Capture(configuration, values);
    }

    internal static void AssertBits(TensorView expected, TensorView actual)
    {
        Assert.Equal(expected.ElementDType, actual.ElementDType);
        Assert.Equal(expected.Shape, actual.Shape);
        if (expected.ElementDType == ElementDType.BFloat16)
        {
            ReadOnlySpan<BFloat16> left = expected.GetReadOnlyStorage<BFloat16>();
            ReadOnlySpan<BFloat16> right = actual.GetReadOnlyStorage<BFloat16>();
            for (int index = 0; index < left.Length; index++)
            {
                Assert.Equal(
                    BitConverter.BFloat16ToUInt16Bits(left[index]),
                    BitConverter.BFloat16ToUInt16Bits(right[index])
                );
            }
            return;
        }

        ReadOnlySpan<float> leftBinary32 = expected.GetReadOnlyStorage<float>();
        ReadOnlySpan<float> rightBinary32 = actual.GetReadOnlyStorage<float>();
        for (int index = 0; index < leftBinary32.Length; index++)
        {
            Assert.Equal(
                BitConverter.SingleToInt32Bits(leftBinary32[index]),
                BitConverter.SingleToInt32Bits(rightBinary32[index])
            );
        }
    }

    internal static void AssertCaches(ActivationCache expected, ActivationCache actual)
    {
        AssertBits(expected.Input, actual.Input);
        AssertBits(expected.Output, actual.Output);
        Assert.Equal(expected.Blocks.Count, actual.Blocks.Count);
        for (int blockIndex = 0; blockIndex < expected.Blocks.Count; blockIndex++)
        {
            BlockActivationRecord left = expected.Blocks[blockIndex];
            BlockActivationRecord right = actual.Blocks[blockIndex];
            AssertBits(left.ResidualStream, right.ResidualStream);
            AssertBits(left.NormalizationScale, right.NormalizationScale);
            AssertBits(left.MeanSquare, right.MeanSquare);
            AssertBits(left.InverseRootMeanSquare, right.InverseRootMeanSquare);
            AssertBits(left.Normalized, right.Normalized);
            AssertBits(left.UpProjection, right.UpProjection);
            AssertBits(left.GateProjection, right.GateProjection);
            AssertBits(left.GatedActivation, right.GatedActivation);
            AssertBits(left.NextResidualStream, right.NextResidualStream);
        }

        FinalNormalizationActivationRecord expectedFinal = expected.FinalNormalization;
        FinalNormalizationActivationRecord actualFinal = actual.FinalNormalization;
        AssertBits(expectedFinal.ResidualStream, actualFinal.ResidualStream);
        AssertBits(expectedFinal.NormalizationScale, actualFinal.NormalizationScale);
        AssertBits(expectedFinal.MeanSquare, actualFinal.MeanSquare);
        AssertBits(expectedFinal.InverseRootMeanSquare, actualFinal.InverseRootMeanSquare);
        AssertBits(expectedFinal.Normalized, actualFinal.Normalized);
    }

    internal static void AssertDiagnostics(
        EducationalDiagnosticRuntimeEvidence expected,
        EducationalDiagnosticRuntimeEvidence actual
    )
    {
        Assert.Equal(expected.BatchIdentity, actual.BatchIdentity);
        AssertBits(expected.PerSampleLosses!, actual.PerSampleLosses!);
        AssertBits(expected.OutputGradient!, actual.OutputGradient!);
        AssertSeries(expected.GatedActivationGradients!, actual.GatedActivationGradients!);
        AssertSeries(expected.LayerActivationGradients!, actual.LayerActivationGradients!);
        AssertSeries(expected.NormalizationOutputGradients!, actual.NormalizationOutputGradients!);
        AssertSeries(expected.AlignedLayerActivationGradients!, actual.AlignedLayerActivationGradients!);
    }

    private static void AssertSeries(IReadOnlyList<TensorView> expected, IReadOnlyList<TensorView> actual)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int index = 0; index < expected.Count; index++)
        {
            AssertBits(expected[index], actual[index]);
        }
    }
}
