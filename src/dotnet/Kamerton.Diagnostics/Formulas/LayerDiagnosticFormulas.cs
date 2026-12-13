using System;
using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics.Formulas;

/// <summary>Per-layer binary64 diagnostic formulas (signal RMS, weight/update L2 norms, and neuron counts).</summary>
internal static class LayerDiagnosticFormulas
{
    internal static DiagnosticFormulaEvaluation Evaluate(DiagnosticFormulaRequest request)
    {
        string field = request.Field.FieldId.Value;
        return field switch
        {
            "diagnostics.raw.v1.per_layer.activation_norm" => SignalNorm(request, DiagnosticLayerSignal.Activation),
            "diagnostics.raw.v1.per_layer.gradient_norm" => SignalNorm(
                request,
                DiagnosticLayerSignal.ActivationGradient
            ),
            "diagnostics.raw.v1.per_layer.weight_norm" => ParameterNorm(request),
            "diagnostics.raw.v1.per_layer.update_norm" => UpdateNorm(request),
            "diagnostics.raw.v1.per_layer.dead_neuron_count" => LayerDiagnosticNeuronCounts.Evaluate(
                request,
                LayerDiagnosticNeuronCountKind.Dead
            ),
            "diagnostics.raw.v1.per_layer.high_error_neuron_count" => LayerDiagnosticNeuronCounts.Evaluate(
                request,
                LayerDiagnosticNeuronCountKind.HighError
            ),
            "diagnostics.raw.v1.per_layer.saturation_count" => LayerDiagnosticNeuronCounts.Evaluate(
                request,
                LayerDiagnosticNeuronCountKind.Saturated
            ),
            _ => throw new DiagnosticException("Per-layer formula identity is outside the closed registry."),
        };
    }

    // RMS over the layer's row-major signal matrix: sqrt((1 / (B * W)) * sum_{r,c} M[r, c]^2).
    private static DiagnosticFormulaEvaluation SignalNorm(
        DiagnosticFormulaRequest request,
        DiagnosticLayerSignal signal
    )
    {
        if (
            !request.EngineSnapshot.TryGetLayerSignal(
                request.SubjectId.PrimaryOrdinal,
                signal,
                out DiagnosticNumericMatrix? matrix
            ) || matrix is null
        )
        {
            return DiagnosticFormulaEvaluationFactory.NoEvidence(
                request,
                signal == DiagnosticLayerSignal.Activation
                    ? DiagnosticUnavailableReasonCode.ActivationSourceUnavailable
                    : DiagnosticUnavailableReasonCode.GradientSourceUnavailable
            );
        }

        RequireLayerSignalShape(request, signal, matrix);
        return ObserveEngineNumber(request, DiagnosticReductions.RootMeanSquare(matrix.Values));
    }

    // Layer weight L2 norm: sqrt(sum_{p in layer weights} sum_i p_i^2).
    private static DiagnosticFormulaEvaluation ParameterNorm(DiagnosticFormulaRequest request)
    {
        double squareSum = 0.0;
        bool found = false;
        foreach (int parameterIndex in LayerParameterIndices(request, LayerParameterScope.WeightsOnly))
        {
            found = true;
            if (
                !request.EngineSnapshot.TryGetParameter(parameterIndex, out DiagnosticNumericSeries? values)
                || values is null
            )
            {
                return DiagnosticFormulaEvaluationFactory.NoEvidence(
                    request,
                    DiagnosticUnavailableReasonCode.ParameterSourceUnavailable
                );
            }

            RequireParameterExtent(request.ParameterPlan[parameterIndex], values);
            squareSum += DiagnosticReductions.SumOfSquares(values, 0, values.Count);
        }

        return found
            ? ObserveEngineNumber(request, Math.Sqrt(squareSum))
            : throw new DiagnosticException("Diagnostic layer has no graph weights.");
    }

    // Layer hypothetical AdamW update L2 norm: sqrt(sum_{p in layer parameters} sum_i delta_p_i^2).
    private static DiagnosticFormulaEvaluation UpdateNorm(DiagnosticFormulaRequest request)
    {
        double squareSum = 0.0;
        bool found = false;
        foreach (int parameterIndex in LayerParameterIndices(request, LayerParameterScope.WeightsAndScale))
        {
            found = true;
            if (
                !WeightBlockUpdateHypothesis.TrySumUpdateSquares(request, parameterIndex, out double parameterSquareSum)
            )
            {
                return DiagnosticFormulaEvaluationFactory.NoEvidence(
                    request,
                    DiagnosticUnavailableReasonCode.UpdateSourceUnavailable
                );
            }

            squareSum += parameterSquareSum;
        }

        return found
            ? ObserveCombinedNumber(request, Math.Sqrt(squareSum))
            : throw new DiagnosticException("Diagnostic layer has no graph parameters.");
    }

    private static IEnumerable<int> LayerParameterIndices(DiagnosticFormulaRequest request, LayerParameterScope scope)
    {
        int layerOrdinal = request.SubjectId.PrimaryOrdinal;
        int blockCount = request.Configuration.ModelConfiguration.BlockCount;
        for (int parameterIndex = 0; parameterIndex < request.ParameterPlan.Count; parameterIndex++)
        {
            if (BelongsToLayer(request.ParameterPlan[parameterIndex], layerOrdinal, scope, blockCount))
            {
                yield return parameterIndex;
            }
        }
    }

    private static void RequireLayerSignalShape(
        DiagnosticFormulaRequest request,
        DiagnosticLayerSignal signal,
        DiagnosticNumericMatrix matrix
    )
    {
        ModelConfiguration configuration = request.Configuration.ModelConfiguration;
        int layerOrdinal = request.SubjectId.PrimaryOrdinal;
        int expectedColumns =
            signal == DiagnosticLayerSignal.ActivationGradient && layerOrdinal == configuration.BlockCount
                ? configuration.OutputWidth
                : configuration.ModelWidth;
        if (
            layerOrdinal < 0
            || layerOrdinal > configuration.BlockCount
            || matrix.RowCount != request.RequireBatchSize()
            || matrix.ColumnCount != expectedColumns
        )
        {
            throw new DiagnosticException("Diagnostic layer signal shape disagrees with configuration.");
        }
    }

    private static bool BelongsToLayer(
        ParameterShapeDescriptor descriptor,
        int layerOrdinal,
        LayerParameterScope scope,
        int blockCount
    )
    {
        return layerOrdinal < blockCount
            ? descriptor.BlockOrdinal == layerOrdinal
                && (
                    descriptor.Kind == ParameterKind.MatrixWeight
                    || scope == LayerParameterScope.WeightsAndScale
                        && descriptor.GraphRole == GraphParameterRole.BlockNormalizationScale
                )
            : layerOrdinal == blockCount
                && descriptor.GraphRole
                    is GraphParameterRole.FinalNormalizationScale
                        or GraphParameterRole.OutputProjectionWeight;
    }

    private static void RequireParameterExtent(ParameterShapeDescriptor descriptor, DiagnosticNumericSeries values)
    {
        if (values.Count != checked((int)descriptor.Shape.ElementCount))
        {
            throw new DiagnosticException("Diagnostic parameter evidence disagrees with its graph shape.");
        }
    }

    private static DiagnosticFormulaEvaluation ObserveEngineNumber(DiagnosticFormulaRequest request, double value)
    {
        return DiagnosticFormulaEngine.ObserveEngine(
            request,
            new DiagnosticRawNumbers(request.Field, [DiagnosticRawValue.Finite(value)])
        );
    }

    private static DiagnosticFormulaEvaluation ObserveCombinedNumber(DiagnosticFormulaRequest request, double value)
    {
        return DiagnosticFormulaEngine.ObserveEngineAndOptimizer(
            request,
            new DiagnosticRawNumbers(request.Field, [DiagnosticRawValue.Finite(value)])
        );
    }

    private enum LayerParameterScope
    {
        WeightsOnly,
        WeightsAndScale,
    }
}
