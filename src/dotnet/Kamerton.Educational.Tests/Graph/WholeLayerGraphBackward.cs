using System;
using System.Collections.Generic;
using System.Globalization;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels.Dense;
using Kamerton.Educational.Kernels.Matrix;
using Kamerton.Educational.Kernels.Residual;
using Kamerton.Educational.Kernels.RmsNorm;
using Kamerton.Educational.Kernels.SwiGlu;

namespace Kamerton.Educational.Tests.Graph;

// Test-only whole-layer reference.
// It calls the unchanged direct tensor operators; this is not another engine or runtime strategy.
internal static class WholeLayerGraphBackward
{
    internal static GraphBackwardResult Execute(
        ModelConfiguration configuration,
        WorkloadConfiguration workload,
        ParameterRegistry masterParameters,
        ComputeParameterRegistry computeParameters,
        ActivationCache activationCache,
        TensorView target,
        string batchIdentity,
        ValidatedExecutionConfiguration executionConfiguration,
        GraphDiagnosticCapture capture = GraphDiagnosticCapture.None
    )
    {
        GraphBackward.AdmitAndConsume(
            configuration,
            workload,
            masterParameters,
            computeParameters,
            activationCache,
            target,
            batchIdentity,
            executionConfiguration,
            capture
        );

        (
            TensorView[]? gatedActivationGradients,
            TensorView[]? layerActivationGradients,
            TensorView[]? normalizationOutputGradients,
            TensorView[]? alignedLayerActivationGradients
        ) = WholeLayerGraphDiagnostics.DiagnosticArrays(configuration, capture);
        GraphLossBackwardResult loss = EvaluateLoss(workload, activationCache, target, executionConfiguration, capture);
        Dictionary<string, TensorView> gradients = [with(StringComparer.Ordinal)];
        TensorView residualGradient = ExecuteOutputAndFinalNormalization(
            configuration,
            computeParameters,
            activationCache,
            loss.OutputGradient,
            executionConfiguration,
            gradients,
            normalizationOutputGradients,
            alignedLayerActivationGradients
        );
        for (int blockIndex = activationCache.Blocks.Count - 1; blockIndex >= 0; blockIndex--)
        {
            layerActivationGradients?[blockIndex] = residualGradient;
            alignedLayerActivationGradients?[blockIndex] = residualGradient;

            residualGradient = ExecuteBlock(
                computeParameters,
                activationCache.Blocks[blockIndex],
                residualGradient,
                executionConfiguration,
                gradients,
                out TensorView gatedActivationGradient,
                normalizationOutputGradients
            );
            gatedActivationGradients?[blockIndex] = gatedActivationGradient;
        }

        (MatrixBackwardResult inputProjection, GradientRegistry registry) = InputProjectionBackward(
            masterParameters,
            computeParameters,
            activationCache,
            residualGradient,
            executionConfiguration,
            gradients
        );
        return new GraphBackwardResult(
            loss.Loss,
            inputProjection.InputGradient,
            registry,
            WholeLayerGraphDiagnostics.CaptureDiagnostics(
                activationCache,
                registry,
                loss,
                capture,
                gatedActivationGradients,
                layerActivationGradients,
                normalizationOutputGradients,
                alignedLayerActivationGradients
            )
        );
    }

    /// <summary>The input projection's backward, then every collected gradient in master-parameter order.</summary>
    private static (MatrixBackwardResult InputProjection, GradientRegistry Registry) InputProjectionBackward(
        ParameterRegistry masterParameters,
        ComputeParameterRegistry computeParameters,
        ActivationCache activationCache,
        TensorView residualGradient,
        ValidatedExecutionConfiguration executionConfiguration,
        Dictionary<string, TensorView> gradients
    )
    {
        MatrixBackwardResult inputProjection = MatrixBackward.Execute(
            activationCache.Input,
            computeParameters.GetTensor(new ParameterName("input_projection.weight")),
            residualGradient,
            executionConfiguration
        );
        AddGradient(gradients, "input_projection.weight", inputProjection.WeightGradient);
        GradientRegistry registry = GradientRegistry.Create(
            masterParameters,
            OrderGradients(masterParameters, gradients)
        );
        return (inputProjection, registry);
    }

    /// <summary>The loss and its output gradient; per-sample losses only when that capture is requested.</summary>
    private static GraphLossBackwardResult EvaluateLoss(
        WorkloadConfiguration workload,
        ActivationCache activationCache,
        TensorView target,
        ValidatedExecutionConfiguration executionConfiguration,
        GraphDiagnosticCapture capture
    )
    {
        return Loss.From(workload)
            .Evaluate(
                activationCache.Output,
                target,
                executionConfiguration,
                capture.HasFlag(GraphDiagnosticCapture.PerSampleLosses)
            );
    }

    private static TensorView ExecuteOutputAndFinalNormalization(
        ModelConfiguration configuration,
        ComputeParameterRegistry parameters,
        ActivationCache cache,
        TensorView outputGradient,
        ValidatedExecutionConfiguration executionConfiguration,
        IDictionary<string, TensorView> gradients,
        TensorView[]? normalizationOutputGradients,
        TensorView[]? alignedLayerActivationGradients
    )
    {
        TensorView outputInputGradient;
        if (configuration.OutputBias)
        {
            DenseBackwardResult outputProjection = DenseBackward.Execute(
                cache.FinalNormalization.Normalized,
                parameters.GetTensor(new ParameterName("output_projection.weight")),
                outputGradient,
                executionConfiguration
            );
            AddGradient(gradients, "output_projection.weight", outputProjection.WeightGradient);
            AddGradient(gradients, "output_projection.bias", outputProjection.BiasGradient);
            outputInputGradient = outputProjection.InputGradient;
        }
        else
        {
            MatrixBackwardResult outputProjection = MatrixBackward.Execute(
                cache.FinalNormalization.Normalized,
                parameters.GetTensor(new ParameterName("output_projection.weight")),
                outputGradient,
                executionConfiguration
            );
            AddGradient(gradients, "output_projection.weight", outputProjection.WeightGradient);
            outputInputGradient = outputProjection.InputGradient;
        }

        normalizationOutputGradients?[^1] = outputInputGradient;
        alignedLayerActivationGradients?[^1] = outputInputGradient;
        RmsNormBackwardResult finalNormalization = RmsNormBackward.Execute(
            cache.FinalNormalization.ResidualStream,
            cache.FinalNormalization.NormalizationScale,
            outputInputGradient,
            cache.FinalNormalization.InverseRootMeanSquare,
            executionConfiguration
        );
        AddGradient(
            gradients,
            "final_normalization.normalization_scale",
            finalNormalization.NormalizationScaleGradient
        );
        return finalNormalization.InputGradient;
    }

    private static TensorView ExecuteBlock(
        ComputeParameterRegistry parameters,
        BlockActivationRecord block,
        TensorView residualGradient,
        ValidatedExecutionConfiguration executionConfiguration,
        IDictionary<string, TensorView> gradients,
        out TensorView gatedActivationGradient,
        TensorView[]? normalizationOutputGradients
    )
    {
        string prefix = "blocks." + block.BlockNumber.ToString("D8", CultureInfo.InvariantCulture) + ".";
        ResidualBackwardResult residual = ResidualBackward.Execute(residualGradient, executionConfiguration);
        MatrixBackwardResult down = MatrixBackward.Execute(
            block.GatedActivation,
            parameters.GetTensor(new ParameterName(prefix + "down_projection.weight")),
            residual.DownProjectionGradient,
            executionConfiguration
        );
        gatedActivationGradient = down.InputGradient;
        SwiGluBackwardResult swiglu = SwiGluBackward.Execute(
            block.UpProjection,
            block.GateProjection,
            down.InputGradient,
            executionConfiguration
        );
        MatrixBackwardResult up = MatrixBackward.Execute(
            block.Normalized,
            parameters.GetTensor(new ParameterName(prefix + "up_projection.weight")),
            swiglu.UpProjectionGradient,
            executionConfiguration
        );
        MatrixBackwardResult gate = MatrixBackward.Execute(
            block.Normalized,
            parameters.GetTensor(new ParameterName(prefix + "gate_projection.weight")),
            swiglu.GateGradient,
            executionConfiguration
        );
        TensorView normalizedGradient = ResidualForward.Execute(
            up.InputGradient,
            gate.InputGradient,
            executionConfiguration
        );
        normalizationOutputGradients?[block.BlockNumber] = normalizedGradient;
        RmsNormBackwardResult normalization = RmsNormBackward.Execute(
            block.ResidualStream,
            block.NormalizationScale,
            normalizedGradient,
            block.InverseRootMeanSquare,
            executionConfiguration
        );
        AddBlockGradients(gradients, prefix, normalization, up, gate, down);
        return ResidualForward.Execute(
            residual.ResidualStreamGradient,
            normalization.InputGradient,
            executionConfiguration
        );
    }

    private static void AddBlockGradients(
        IDictionary<string, TensorView> gradients,
        string prefix,
        RmsNormBackwardResult normalization,
        MatrixBackwardResult up,
        MatrixBackwardResult gate,
        MatrixBackwardResult down
    )
    {
        AddGradient(gradients, prefix + "normalization_scale", normalization.NormalizationScaleGradient);
        AddGradient(gradients, prefix + "up_projection.weight", up.WeightGradient);
        AddGradient(gradients, prefix + "gate_projection.weight", gate.WeightGradient);
        AddGradient(gradients, prefix + "down_projection.weight", down.WeightGradient);
    }

    private static GradientRegistryCandidate[] OrderGradients(
        ParameterRegistry masterParameters,
        Dictionary<string, TensorView> gradients
    )
    {
        if (gradients.Count != masterParameters.Count)
        {
            throw new GradientRegistryException("Graph backward did not produce exactly one gradient per parameter.");
        }

        GradientRegistryCandidate[] ordered = new GradientRegistryCandidate[masterParameters.Count];
        for (int parameterIndex = 0; parameterIndex < ordered.Length; parameterIndex++)
        {
            ParameterRegistryEntry parameter = masterParameters[parameterIndex];
            ordered[parameterIndex] = gradients.TryGetValue(parameter.Name.CanonicalName, out TensorView? gradient)
                ? new GradientRegistryCandidate(parameter.Name, gradient)
                : throw new GradientRegistryException(
                    $"Graph backward omitted gradient {parameter.Name.CanonicalName}."
                );
        }

        return ordered;
    }

    private static void AddGradient(IDictionary<string, TensorView> gradients, string name, TensorView gradient)
    {
        if (!gradients.TryAdd(name, gradient))
        {
            throw new GradientRegistryException($"Graph backward duplicated gradient {name}.");
        }
    }
}
