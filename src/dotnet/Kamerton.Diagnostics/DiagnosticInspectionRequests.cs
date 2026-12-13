using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics;

/// <summary>The configuration and snapshots one diagnostic inspection reads.</summary>
internal sealed record DiagnosticInspectionRequest(
    IAdmittedConfiguration Configuration,
    IReadOnlyDiagnosticEngineSnapshot EngineSnapshot,
    IReadOnlyDiagnosticOptimizerSnapshot? OptimizerSnapshot
);

/// <summary>One formula evaluation: inspection evidence for one subject and field with its parameter plan.</summary>
internal sealed record DiagnosticFormulaRequest(
    IAdmittedConfiguration Configuration,
    ParameterShapePlan ParameterPlan,
    string SnapshotIdentitySha256,
    IReadOnlyDiagnosticEngineSnapshot EngineSnapshot,
    IReadOnlyDiagnosticOptimizerSnapshot? OptimizerSnapshot,
    DiagnosticSubjectId SubjectId,
    DiagnosticFieldDefinition Field
) : IDiagnosticFormulaSubject
{
    string IDiagnosticFormulaSubject.ConfigurationSha256 => Configuration.ConfigurationSha256;

    internal int RequireBatchSize()
    {
        return Configuration.WorkloadConfiguration?.BatchSize
            ?? throw new DiagnosticException("Batch diagnostic evidence requires an explicit workload configuration.");
    }
}
