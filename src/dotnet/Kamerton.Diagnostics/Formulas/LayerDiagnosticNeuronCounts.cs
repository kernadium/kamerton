using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics.Formulas;

/// <summary>Closed set of per-layer neuron-threshold diagnostic counts.</summary>
internal enum LayerDiagnosticNeuronCountKind
{
    Dead,
    HighError,
    Saturated,
}

/// <summary>Per-layer neuron threshold counts evaluated directly over row-major block signal matrices.</summary>
internal static class LayerDiagnosticNeuronCounts
{
    internal static DiagnosticFormulaEvaluation Evaluate(
        DiagnosticFormulaRequest request,
        LayerDiagnosticNeuronCountKind countKind
    )
    {
        int blockCount = request.Configuration.ModelConfiguration.BlockCount;
        int layerOrdinal = request.SubjectId.PrimaryOrdinal;
        if (layerOrdinal == blockCount)
        {
            return ObserveCount(request, 0);
        }

        if (layerOrdinal < 0 || layerOrdinal >= blockCount)
        {
            throw new DiagnosticException("Diagnostic layer ordinal is outside the graph roster.");
        }

        return countKind switch
        {
            LayerDiagnosticNeuronCountKind.Dead => CountDead(request, layerOrdinal),
            LayerDiagnosticNeuronCountKind.HighError => CountHighError(request, layerOrdinal),
            LayerDiagnosticNeuronCountKind.Saturated => CountSaturated(request, layerOrdinal),
            _ => throw new DiagnosticException("Diagnostic neuron count kind is invalid."),
        };
    }

    // Dead neuron: fraction(|a_i| < 1e-8) > 0.99.
    private static DiagnosticFormulaEvaluation CountDead(DiagnosticFormulaRequest request, int blockNumber)
    {
        if (
            !DiagnosticSignalQueries.TryGetNeuronMatrix(
                request,
                blockNumber,
                DiagnosticNeuronSignal.Activation,
                out DiagnosticNumericMatrix? activation
            )
        )
        {
            return DiagnosticFormulaEvaluationFactory.NoEvidence(
                request,
                DiagnosticUnavailableReasonCode.ActivationSourceUnavailable
            );
        }

        ulong count = 0;
        for (int neuronIndex = 0; neuronIndex < activation.ColumnCount; neuronIndex++)
        {
            double zeroFraction = DiagnosticReductions.StrictAbsoluteFraction(
                activation,
                neuronIndex,
                DiagnosticReductions.ZeroAbsolute
            );
            count += zeroFraction > DiagnosticReductions.DeadZeroFraction ? 1UL : 0UL;
        }

        return ObserveCount(request, count);
    }

    // High-error neuron: |Pearson(a, per_sample_loss)| > 0.5.
    private static DiagnosticFormulaEvaluation CountHighError(DiagnosticFormulaRequest request, int blockNumber)
    {
        if (
            !DiagnosticSignalQueries.TryGetCorrelationInputs(
                request,
                blockNumber,
                requiredColumnIndex: null,
                out DiagnosticNumericMatrix? activation,
                out DiagnosticNumericSeries? perSampleLosses,
                out DiagnosticUnavailableReasonCode unavailableReason
            )
        )
        {
            return DiagnosticFormulaEvaluationFactory.NoEvidence(request, unavailableReason);
        }

        ulong count = 0;
        for (int neuronIndex = 0; neuronIndex < activation.ColumnCount; neuronIndex++)
        {
            double correlation = DiagnosticReductions.ErrorCorrelation(activation, neuronIndex, perSampleLosses);
            count += correlation > DiagnosticReductions.HighErrorCorrelation ? 1UL : 0UL;
        }

        return ObserveCount(request, count);
    }

    // Saturated gate neuron: mean(sigmoid(z)) > 0.99 or mean(sigmoid(z)) < 0.01.
    private static DiagnosticFormulaEvaluation CountSaturated(DiagnosticFormulaRequest request, int blockNumber)
    {
        if (
            !DiagnosticSignalQueries.TryGetNeuronMatrix(
                request,
                blockNumber,
                DiagnosticNeuronSignal.GatePreactivation,
                out DiagnosticNumericMatrix? gate
            )
        )
        {
            return DiagnosticFormulaEvaluationFactory.NoEvidence(
                request,
                DiagnosticUnavailableReasonCode.GateSourceUnavailable
            );
        }

        ulong count = 0;
        for (int neuronIndex = 0; neuronIndex < gate.ColumnCount; neuronIndex++)
        {
            (_, double meanSigmoid) = DiagnosticReductions.GateRates(gate, neuronIndex);
            count += meanSigmoid > DiagnosticReductions.SaturatedOpenMean ? 1UL : 0UL;
            count += meanSigmoid < DiagnosticReductions.SaturatedClosedMean ? 1UL : 0UL;
        }

        return ObserveCount(request, count);
    }

    private static DiagnosticFormulaEvaluation ObserveCount(DiagnosticFormulaRequest request, ulong value)
    {
        return DiagnosticFormulaEngine.ObserveEngine(
            request,
            new DiagnosticRawNumbers(request.Field, [DiagnosticRawValue.Unsigned(value)])
        );
    }
}
