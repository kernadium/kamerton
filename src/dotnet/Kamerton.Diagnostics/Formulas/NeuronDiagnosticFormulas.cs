using System;
using System.Diagnostics.CodeAnalysis;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics.Formulas;

/// <summary>Per-neuron binary64 diagnostic formulas over block signal and down-projection snapshots.</summary>
internal static class NeuronDiagnosticFormulas
{
    internal static DiagnosticFormulaEvaluation Evaluate(DiagnosticFormulaRequest request)
    {
        string field = request.Field.FieldId.Value;
        return field switch
        {
            "diagnostics.raw.v1.per_neuron.activation_statistics" => Statistics(
                request,
                DiagnosticNeuronSignal.Activation
            ),
            "diagnostics.raw.v1.per_neuron.gradient_statistics" => Statistics(request, DiagnosticNeuronSignal.Gradient),
            "diagnostics.raw.v1.per_neuron.zero_fraction" => Fraction(request, DiagnosticReductions.ZeroAbsolute),
            "diagnostics.raw.v1.per_neuron.near_zero_fraction" => Fraction(
                request,
                DiagnosticReductions.NearZeroAbsolute
            ),
            "diagnostics.raw.v1.per_neuron.contribution_score" => Contribution(request),
            "diagnostics.raw.v1.per_neuron.error_correlation_score" => Correlation(request),
            "diagnostics.raw.v1.per_neuron.gate_open_rate" => GateRates(request),
            _ => throw new DiagnosticException("Per-neuron formula identity is outside the closed registry."),
        };
    }

    private static DiagnosticFormulaEvaluation Statistics(
        DiagnosticFormulaRequest request,
        DiagnosticNeuronSignal signal
    )
    {
        if (!TryGetNeuronMatrix(request, signal, out DiagnosticNumericMatrix? matrix, out int neuronIndex))
        {
            return DiagnosticFormulaEvaluationFactory.NoEvidence(request, ReasonFor(signal));
        }

        DiagnosticRawNumbers statistics =
            signal == DiagnosticNeuronSignal.Activation
                ? DiagnosticReductions.ActivationStatistics(request.Field, matrix, neuronIndex)
                : DiagnosticReductions.GradientStatistics(request.Field, matrix, neuronIndex);
        return DiagnosticFormulaEngine.ObserveEngine(request, statistics);
    }

    private static DiagnosticFormulaEvaluation Fraction(
        DiagnosticFormulaRequest request,
        double strictAbsoluteThreshold
    )
    {
        return TryGetNeuronMatrix(
            request,
            DiagnosticNeuronSignal.Activation,
            out DiagnosticNumericMatrix? matrix,
            out int neuronIndex
        )
            ? ObserveNumber(
                request,
                DiagnosticReductions.StrictAbsoluteFraction(matrix, neuronIndex, strictAbsoluteThreshold)
            )
            : DiagnosticFormulaEvaluationFactory.NoEvidence(
                request,
                DiagnosticUnavailableReasonCode.ActivationSourceUnavailable
            );
    }

    // Contribution score: mean(|a_j|) * ||W_down[:, j]||_2.
    private static DiagnosticFormulaEvaluation Contribution(DiagnosticFormulaRequest request)
    {
        if (
            !TryGetNeuronMatrix(
                request,
                DiagnosticNeuronSignal.Activation,
                out DiagnosticNumericMatrix? activation,
                out int neuronIndex
            )
        )
        {
            return DiagnosticFormulaEvaluationFactory.NoEvidence(
                request,
                DiagnosticUnavailableReasonCode.ActivationSourceUnavailable
            );
        }

        if (!TryGetDownProjection(request, out DiagnosticNumericSeries? downProjection))
        {
            return DiagnosticFormulaEvaluationFactory.NoEvidence(
                request,
                DiagnosticUnavailableReasonCode.ParameterSourceUnavailable
            );
        }

        int intermediateWidth = request.Configuration.ModelConfiguration.IntermediateWidth;
        int outputRows = checked(downProjection.Count / intermediateWidth);
        double outgoingSquareSum = 0.0;
        for (int outputRow = 0; outputRow < outputRows; outputRow++)
        {
            double weight = downProjection[checked((outputRow * intermediateWidth) + neuronIndex)];
            outgoingSquareSum += weight * weight;
        }

        double contribution = DiagnosticReductions.MeanAbsolute(activation, neuronIndex) * Math.Sqrt(outgoingSquareSum);
        return ObserveNumber(request, contribution);
    }

    private static DiagnosticFormulaEvaluation Correlation(DiagnosticFormulaRequest request)
    {
        int neuronIndex = request.SubjectId.MemberOrdinal!.Value;
        if (
            !DiagnosticSignalQueries.TryGetCorrelationInputs(
                request,
                request.SubjectId.PrimaryOrdinal,
                requiredColumnIndex: neuronIndex,
                out DiagnosticNumericMatrix? activation,
                out DiagnosticNumericSeries? perSampleLosses,
                out DiagnosticUnavailableReasonCode unavailableReason
            )
        )
        {
            return DiagnosticFormulaEvaluationFactory.NoEvidence(request, unavailableReason);
        }

        return ObserveNumber(request, DiagnosticReductions.ErrorCorrelation(activation, neuronIndex, perSampleLosses));
    }

    private static DiagnosticFormulaEvaluation GateRates(DiagnosticFormulaRequest request)
    {
        if (
            !TryGetNeuronMatrix(
                request,
                DiagnosticNeuronSignal.GatePreactivation,
                out DiagnosticNumericMatrix? gate,
                out int neuronIndex
            )
        )
        {
            return DiagnosticFormulaEvaluationFactory.NoEvidence(
                request,
                DiagnosticUnavailableReasonCode.GateSourceUnavailable
            );
        }

        (double openRate, double meanSigmoid) = DiagnosticReductions.GateRates(gate, neuronIndex);
        return DiagnosticFormulaEngine.ObserveEngine(
            request,
            new DiagnosticRawNumbers(
                request.Field,
                [DiagnosticRawValue.Finite(openRate), DiagnosticRawValue.Finite(meanSigmoid)]
            )
        );
    }

    private static bool TryGetNeuronMatrix(
        DiagnosticFormulaRequest request,
        DiagnosticNeuronSignal signal,
        [NotNullWhen(true)] out DiagnosticNumericMatrix? matrix,
        out int neuronIndex
    )
    {
        neuronIndex = request.SubjectId.MemberOrdinal!.Value;
        if (!DiagnosticSignalQueries.TryGetNeuronMatrix(request, request.SubjectId.PrimaryOrdinal, signal, out matrix))
        {
            return false;
        }

        DiagnosticReductions.RequireColumn(matrix, neuronIndex);
        return true;
    }

    private static bool TryGetDownProjection(
        DiagnosticFormulaRequest request,
        [NotNullWhen(true)] out DiagnosticNumericSeries? values
    )
    {
        for (int parameterIndex = 0; parameterIndex < request.ParameterPlan.Count; parameterIndex++)
        {
            ParameterShapeDescriptor descriptor = request.ParameterPlan[parameterIndex];
            if (
                descriptor.GraphRole != GraphParameterRole.BlockDownProjectionWeight
                || descriptor.BlockOrdinal != request.SubjectId.PrimaryOrdinal
            )
            {
                continue;
            }

            ModelConfiguration configuration = request.Configuration.ModelConfiguration;
            if (
                descriptor.Shape.Rank != 2
                || descriptor.Shape[0] != checked((ulong)configuration.ModelWidth)
                || descriptor.Shape[1] != checked((ulong)configuration.IntermediateWidth)
            )
            {
                throw new DiagnosticException("Diagnostic down-projection descriptor has an invalid graph shape.");
            }

            bool available = request.EngineSnapshot.TryGetParameter(parameterIndex, out values);
            if (available && values!.Count != checked((int)descriptor.Shape.ElementCount))
            {
                throw new DiagnosticException("Diagnostic down-projection evidence disagrees with its exact extent.");
            }

            return available;
        }

        throw new DiagnosticException("Diagnostic block has no down-projection parameter.");
    }

    private static DiagnosticFormulaEvaluation ObserveNumber(DiagnosticFormulaRequest request, double value)
    {
        return DiagnosticFormulaEngine.ObserveEngine(
            request,
            new DiagnosticRawNumbers(request.Field, [DiagnosticRawValue.Finite(value)])
        );
    }

    private static DiagnosticUnavailableReasonCode ReasonFor(DiagnosticNeuronSignal signal)
    {
        return signal switch
        {
            DiagnosticNeuronSignal.Activation => DiagnosticUnavailableReasonCode.ActivationSourceUnavailable,
            DiagnosticNeuronSignal.Gradient => DiagnosticUnavailableReasonCode.GradientSourceUnavailable,
            DiagnosticNeuronSignal.GatePreactivation => DiagnosticUnavailableReasonCode.GateSourceUnavailable,
            _ => throw new DiagnosticException("Diagnostic neuron signal is outside the closed registry."),
        };
    }
}
