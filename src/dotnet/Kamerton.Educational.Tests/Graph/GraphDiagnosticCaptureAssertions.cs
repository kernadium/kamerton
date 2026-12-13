using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Kernels.Matrix;
using Kamerton.Educational.Kernels.Residual;
using Kamerton.Educational.Kernels.RmsNorm;
using Kamerton.Educational.Kernels.SwiGlu;
using Kamerton.Educational.Tests.Tensor.View;
using Xunit;

namespace Kamerton.Educational.Tests.Graph;

/// <summary>Checks that captured diagnostic signals and RMSNorm operands are the backward's actual values.</summary>
internal static class GraphDiagnosticCaptureAssertions
{
    internal static void AssertSignalSources(
        GraphDiagnosticCaptureFixture fixture,
        ActivationCache cache,
        EducationalDiagnosticRuntimeEvidence evidence
    )
    {
        IReadOnlyList<TensorView> layers = Assert.IsAssignableFrom<IReadOnlyList<TensorView>>(
            evidence.LayerActivationGradients
        );
        IReadOnlyList<TensorView> neurons = Assert.IsAssignableFrom<IReadOnlyList<TensorView>>(
            evidence.GatedActivationGradients
        );
        Assert.Equal(cache.Blocks.Count + 1, layers.Count);
        Assert.Equal(cache.Blocks.Count, neurons.Count);
        IReadOnlyList<TensorView> normalizationOutputs = Assert.IsAssignableFrom<IReadOnlyList<TensorView>>(
            evidence.NormalizationOutputGradients
        );
        Assert.Equal(cache.Blocks.Count + 1, normalizationOutputs.Count);
        Assert.Throws<NotSupportedException>(() =>
            ((IList<TensorView>)normalizationOutputs)[0] = normalizationOutputs[1]
        );
        Assert.Throws<NotSupportedException>(() => ((IList<TensorView>)layers)[0] = layers[1]);
        Assert.Throws<NotSupportedException>(() => ((IList<TensorView>)neurons)[0] = neurons[1]);
        // Independent operator calls check the retained tensor roles; production performs no replay.
        GraphLossBackwardResult loss = Loss.From(fixture.Configuration.WorkloadConfiguration!)
            .Evaluate(cache.Output, fixture.Target, fixture.Execution);
        TensorBitAssertions.Equal(loss.OutputGradient, layers[^1]);
        MatrixBackwardResult projection = MatrixBackward.Execute(
            cache.FinalNormalization.Normalized,
            fixture.Compute.GetTensor(new ParameterName("output_projection.weight")),
            loss.OutputGradient,
            fixture.Execution
        );
        TensorBitAssertions.Equal(projection.InputGradient, normalizationOutputs[^1]);
        Assert.NotSame(layers[^1], normalizationOutputs[^1]);
        Assert.Same(
            cache.FinalNormalization.ResidualStream,
            evidence.ActivationCache!.FinalNormalization.ResidualStream
        );
        Assert.Same(
            cache.FinalNormalization.InverseRootMeanSquare,
            evidence.ActivationCache.FinalNormalization.InverseRootMeanSquare
        );
        Assert.Equal(
            ElementDType.Binary32,
            evidence.ActivationCache.FinalNormalization.InverseRootMeanSquare.ElementDType
        );
        RmsNormBackwardResult normalization = RmsNormBackward.Execute(
            cache.FinalNormalization.ResidualStream,
            cache.FinalNormalization.NormalizationScale,
            projection.InputGradient,
            cache.FinalNormalization.InverseRootMeanSquare,
            fixture.Execution
        );
        TensorBitAssertions.Equal(normalization.InputGradient, layers[^2]);
        for (int blockNumber = 0; blockNumber < cache.Blocks.Count; blockNumber++)
        {
            MatrixBackwardResult down = MatrixBackward.Execute(
                cache.Blocks[blockNumber].GatedActivation,
                fixture.Compute.GetTensor(
                    new ParameterName(FormattableString.Invariant($"blocks.{blockNumber:D8}.down_projection.weight"))
                ),
                layers[blockNumber],
                fixture.Execution
            );
            TensorBitAssertions.Equal(down.InputGradient, neurons[blockNumber]);
            AssertNormalizationOperand(fixture, cache.Blocks[blockNumber], evidence, down.InputGradient);
        }
    }

    internal static void AssertNormalizationOperand(
        GraphDiagnosticCaptureFixture fixture,
        BlockActivationRecord block,
        EducationalDiagnosticRuntimeEvidence evidence,
        TensorView gatedGradient
    )
    {
        string prefix = FormattableString.Invariant($"blocks.{block.BlockNumber:D8}.");
        SwiGluBackwardResult swiglu = SwiGluBackward.Execute(
            block.UpProjection,
            block.GateProjection,
            gatedGradient,
            fixture.Execution
        );
        MatrixBackwardResult up = MatrixBackward.Execute(
            block.Normalized,
            fixture.Compute.GetTensor(new ParameterName(prefix + "up_projection.weight")),
            swiglu.UpProjectionGradient,
            fixture.Execution
        );
        MatrixBackwardResult gate = MatrixBackward.Execute(
            block.Normalized,
            fixture.Compute.GetTensor(new ParameterName(prefix + "gate_projection.weight")),
            swiglu.GateGradient,
            fixture.Execution
        );
        TensorView normalizedGradient = ResidualForward.Execute(
            up.InputGradient,
            gate.InputGradient,
            fixture.Execution
        );
        TensorView retained = evidence.NormalizationOutputGradients![block.BlockNumber];
        TensorBitAssertions.Equal(normalizedGradient, retained);
        Assert.Equal(block.Normalized.Shape, retained.Shape);
        Assert.Equal(block.Normalized.ElementDType, retained.ElementDType);
        Assert.NotSame(evidence.LayerActivationGradients![block.BlockNumber], retained);
        Assert.Same(block.ResidualStream, evidence.ActivationCache!.Blocks[block.BlockNumber].ResidualStream);
        Assert.Same(
            block.InverseRootMeanSquare,
            evidence.ActivationCache.Blocks[block.BlockNumber].InverseRootMeanSquare
        );
        Assert.Equal(ElementDType.Binary32, block.InverseRootMeanSquare.ElementDType);
    }
}
