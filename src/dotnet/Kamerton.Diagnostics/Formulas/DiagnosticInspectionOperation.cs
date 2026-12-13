using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics.Formulas;

/// <summary>Evaluates every registered diagnostic subject and field over authenticated read-only snapshots.</summary>
internal static class DiagnosticInspectionOperation
{
    internal static DiagnosticInspection Inspect(DiagnosticInspectionRequest request)
    {
        string snapshotIdentity = DiagnosticInspectionAuthentication.AuthenticateSnapshots(request);
        IReadOnlyList<DiagnosticSubjectId> subjects = DiagnosticSubjectRegistry.Create(
            request.Configuration.ModelConfiguration,
            out ParameterShapePlan parameterPlan
        );
        IReadOnlyList<DiagnosticFieldDefinition> fields = DiagnosticFieldRegistry.All;
        int metricCount = CountMetrics(subjects, fields);
        DiagnosticMetric[] metrics = new DiagnosticMetric[metricCount];
        int metricIndex = 0;
        for (int subjectIndex = 0; subjectIndex < subjects.Count; subjectIndex++)
        {
            DiagnosticSubjectId subject = subjects[subjectIndex];
            for (int fieldIndex = 0; fieldIndex < fields.Count; fieldIndex++)
            {
                DiagnosticFieldDefinition field = fields[fieldIndex];
                if (field.Level != subject.Level)
                {
                    continue;
                }

                DiagnosticFormulaRequest formulaRequest = new(
                    request.Configuration,
                    parameterPlan,
                    snapshotIdentity,
                    request.EngineSnapshot,
                    request.OptimizerSnapshot,
                    subject,
                    field
                );
                DiagnosticFormulaEvaluation evaluation = DiagnosticFormulaEngine.Evaluate(formulaRequest);
                DiagnosticInspectionAuthentication.AuthenticateEvaluation(formulaRequest, evaluation);
                metrics[metricIndex++] = new DiagnosticMetric(
                    subject,
                    field,
                    evaluation.Disposition,
                    evaluation.RawNumbers,
                    evaluation.Provenance,
                    evaluation.UnavailableReason,
                    evaluation.EvaluationIdentitySha256
                );
            }
        }

        if (metricIndex != metrics.Length)
        {
            throw new DiagnosticException("Diagnostic inspection did not fill the complete metric roster.");
        }

        return DiagnosticInspectionFactory.Create(request.Configuration.ConfigurationSha256, snapshotIdentity, metrics);
    }

    private static int CountMetrics(
        IReadOnlyList<DiagnosticSubjectId> subjects,
        IReadOnlyList<DiagnosticFieldDefinition> fields
    )
    {
        int metricCount = 0;
        for (int subjectIndex = 0; subjectIndex < subjects.Count; subjectIndex++)
        {
            DiagnosticLevel level = subjects[subjectIndex].Level;
            for (int fieldIndex = 0; fieldIndex < fields.Count; fieldIndex++)
            {
                if (fields[fieldIndex].Level == level)
                {
                    metricCount = checked(metricCount + 1);
                }
            }
        }

        return metricCount;
    }
}
