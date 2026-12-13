using System;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics.Formulas;

/// <summary>Routes one diagnostic formula request to its subject-level evaluator and binds provenance.</summary>
internal static class DiagnosticFormulaEngine
{
    internal static DiagnosticFormulaEvaluation Evaluate(DiagnosticFormulaRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return request.SubjectId.Level switch
        {
            DiagnosticLevel.PerNeuron => NeuronDiagnosticFormulas.Evaluate(request),
            DiagnosticLevel.PerWeightBlock => WeightBlockDiagnosticFormulas.Evaluate(request),
            DiagnosticLevel.PerLayer => LayerDiagnosticFormulas.Evaluate(request),
            _ => throw new DiagnosticException("Diagnostic subject level is outside the formula registry."),
        };
    }

    internal static DiagnosticFormulaEvaluation ObserveEngine(
        DiagnosticFormulaRequest request,
        DiagnosticRawNumbers values
    )
    {
        return Observe(
            request,
            values,
            DiagnosticProvenanceClass.EngineSnapshot,
            request.EngineSnapshot.SnapshotIdentitySha256
        );
    }

    internal static DiagnosticFormulaEvaluation ObserveOptimizer(
        DiagnosticFormulaRequest request,
        DiagnosticRawNumbers values
    )
    {
        IReadOnlyDiagnosticOptimizerSnapshot optimizer = request.OptimizerSnapshot
            ?? throw new DiagnosticException("Optimizer evidence is not present.");
        return Observe(request, values, DiagnosticProvenanceClass.OptimizerSnapshot, optimizer.SnapshotIdentitySha256);
    }

    internal static DiagnosticFormulaEvaluation ObserveEngineAndOptimizer(
        DiagnosticFormulaRequest request,
        DiagnosticRawNumbers values
    )
    {
        _ = request.OptimizerSnapshot ?? throw new DiagnosticException("Optimizer evidence is not present.");
        return Observe(
            request,
            values,
            DiagnosticProvenanceClass.EngineAndOptimizerSnapshots,
            request.SnapshotIdentitySha256
        );
    }

    private static DiagnosticFormulaEvaluation Observe(
        DiagnosticFormulaRequest request,
        DiagnosticRawNumbers values,
        DiagnosticProvenanceClass provenanceClass,
        string evidenceIdentitySha256
    )
    {
        return DiagnosticFormulaEvaluationFactory.Observed(
            request,
            values,
            new DiagnosticProvenance(provenanceClass, evidenceIdentitySha256)
        );
    }
}
