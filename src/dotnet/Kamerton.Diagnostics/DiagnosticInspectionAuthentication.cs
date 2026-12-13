using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics;

/// <summary>The snapshot and formula-output authentication that both engines' diagnostic inspections share.</summary>
internal static class DiagnosticInspectionAuthentication
{
    /// <summary>Checks the request's parts are present, then authenticates its snapshots.</summary>
    internal static string AuthenticateSnapshots(DiagnosticInspectionRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(request.Configuration);
        ArgumentNullException.ThrowIfNull(request.EngineSnapshot);
        return AuthenticateSnapshots(
            request.Configuration.ConfigurationSha256,
            request.Configuration.OptimizerConfiguration,
            request.EngineSnapshot,
            request.OptimizerSnapshot
        );
    }

    /// <summary>Authenticates both snapshots against the configuration, then returns their joint identity.</summary>
    private static string AuthenticateSnapshots(
        string configurationSha256,
        OptimizerConfiguration? optimizerConfiguration,
        IReadOnlyDiagnosticEngineSnapshot engineSnapshot,
        IReadOnlyDiagnosticOptimizerSnapshot? optimizerSnapshot
    )
    {
        _ = DiagnosticIdentity.RequireSha256(engineSnapshot.SnapshotIdentitySha256, "Diagnostic engine snapshot");
        if (!string.Equals(engineSnapshot.ConfigurationSha256, configurationSha256, StringComparison.Ordinal))
        {
            throw new DiagnosticException("Diagnostic engine snapshot belongs to another configuration.");
        }

        if (optimizerSnapshot is not null)
        {
            OptimizerConfiguration optimizer = optimizerConfiguration
                ?? throw new DiagnosticException("Diagnostic optimizer evidence requires a training configuration.");
            _ = DiagnosticIdentity.RequireSha256(
                optimizerSnapshot.SnapshotIdentitySha256,
                "Diagnostic optimizer snapshot"
            );
            if (
                !string.Equals(optimizerSnapshot.ConfigurationSha256, configurationSha256, StringComparison.Ordinal)
                || !string.Equals(
                    optimizerSnapshot.ParameterGenerationId,
                    engineSnapshot.ParameterGenerationId,
                    StringComparison.Ordinal
                )
                || !string.Equals(
                    optimizerSnapshot.OptimizerVariantId,
                    OptimizerVariantContract.GetId(optimizer.OptimizerVariant),
                    StringComparison.Ordinal
                )
            )
            {
                throw new DiagnosticException(
                    "Diagnostic engine and optimizer snapshots do not share one generation and variant."
                );
            }
        }

        return DiagnosticSnapshotIdentity.Compute(
            configurationSha256,
            engineSnapshot.SnapshotIdentitySha256,
            optimizerSnapshot?.SnapshotIdentitySha256
        );
    }

    internal static void AuthenticateEvaluation(
        IDiagnosticFormulaSubject request,
        DiagnosticFormulaEvaluation evaluation
    )
    {
        string expectedIdentity = DiagnosticFormulaEvaluationIdentity.Compute(
            request.ConfigurationSha256,
            request.SnapshotIdentitySha256,
            request.SubjectId,
            request.Field,
            evaluation.Disposition,
            evaluation.RawNumbers,
            evaluation.Provenance,
            evaluation.UnavailableReason
        );
        if (
            !string.Equals(evaluation.ConfigurationSha256, request.ConfigurationSha256, StringComparison.Ordinal)
            || !string.Equals(
                evaluation.SnapshotIdentitySha256,
                request.SnapshotIdentitySha256,
                StringComparison.Ordinal
            )
            || evaluation.SubjectId != request.SubjectId
            || !evaluation.Field.Equals(request.Field)
            || !string.Equals(evaluation.EvaluationIdentitySha256, expectedIdentity, StringComparison.Ordinal)
            || evaluation.Provenance is not null
                && evaluation.Provenance.ProvenanceClass != request.Field.ProvenanceClass
        )
        {
            throw new DiagnosticException(
                "Diagnostic formula output failed formula, provenance, or digest authentication."
            );
        }
    }
}
