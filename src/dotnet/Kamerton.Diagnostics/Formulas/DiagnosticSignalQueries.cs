using System.Diagnostics.CodeAnalysis;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics.Formulas;

/// <summary>Shared shape-validated snapshot lookups for neuron and per-sample-loss diagnostic formulas.</summary>
internal static class DiagnosticSignalQueries
{
    internal static bool TryGetNeuronMatrix(
        DiagnosticFormulaRequest request,
        int blockNumber,
        DiagnosticNeuronSignal signal,
        [NotNullWhen(true)] out DiagnosticNumericMatrix? matrix
    )
    {
        if (!request.EngineSnapshot.TryGetNeuronSignal(blockNumber, signal, out matrix) || matrix is null)
        {
            return false;
        }

        ModelConfiguration configuration = request.Configuration.ModelConfiguration;
        if (matrix.RowCount != request.RequireBatchSize() || matrix.ColumnCount != configuration.IntermediateWidth)
        {
            throw new DiagnosticException("Diagnostic neuron signal shape disagrees with configuration.");
        }

        return true;
    }

    internal static bool TryGetCorrelationInputs(
        DiagnosticFormulaRequest request,
        int blockNumber,
        int? requiredColumnIndex,
        [NotNullWhen(true)] out DiagnosticNumericMatrix? activation,
        [NotNullWhen(true)] out DiagnosticNumericSeries? perSampleLosses,
        out DiagnosticUnavailableReasonCode unavailableReason
    )
    {
        perSampleLosses = null;
        if (!TryGetNeuronMatrix(request, blockNumber, DiagnosticNeuronSignal.Activation, out activation))
        {
            unavailableReason = DiagnosticUnavailableReasonCode.ActivationSourceUnavailable;
            return false;
        }

        if (requiredColumnIndex is int columnIndex)
        {
            DiagnosticReductions.RequireColumn(activation, columnIndex);
        }

        if (!request.EngineSnapshot.TryGetPerSampleLosses(out perSampleLosses) || perSampleLosses is null)
        {
            unavailableReason = DiagnosticUnavailableReasonCode.LossSourceUnavailable;
            return false;
        }

        if (perSampleLosses.Count != request.RequireBatchSize())
        {
            throw new DiagnosticException("Diagnostic per-sample loss shape disagrees with configuration.");
        }

        unavailableReason = default;
        return true;
    }
}
