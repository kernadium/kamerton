using System;
using Kamerton.Diagnostics;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Runner.Training;

namespace Kamerton.Educational.Runner.Diagnostic;

/// <summary>Production composition of read-only engine and optimizer evidence for inspect.</summary>
internal static class EducationalDiagnosticSnapshotFactory
{
    internal static DiagnosticInspectionRequest Capture(
        AdmittedConfiguration configuration,
        EducationalTrainingSnapshot trainingSnapshot,
        EducationalDiagnosticRuntimeEvidence? runtimeEvidence = null
    )
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(trainingSnapshot);
        EducationalDiagnosticEngineSnapshot engine = EducationalDiagnosticEngineSnapshot.Capture(
            configuration,
            trainingSnapshot,
            runtimeEvidence
        );
        EducationalDiagnosticOptimizerSnapshot? optimizer = configuration.OptimizerConfiguration is null
            ? null
            : EducationalDiagnosticOptimizerSnapshot.Capture(configuration, trainingSnapshot);
        return new DiagnosticInspectionRequest(configuration, engine, optimizer);
    }
}
