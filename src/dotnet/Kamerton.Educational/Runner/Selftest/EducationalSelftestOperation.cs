using System;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Diagnostics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine.ScalarSemantics;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.Capability;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Strict;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Runner.Selftest;

/// <summary>Prepared engine-owned selftest operation; public dispatch remains held for the stamped bundle.</summary>
internal static class EducationalSelftestOperation
{
    internal static int Execute(
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution,
        Func<string, byte[]>? readResource = null
    )
    {
        return SelftestOperationOrchestrator.Execute(
            new SelftestOperationRequest(
                request,
                requestSha256,
                plan,
                typeof(EducationalSelftestOperation).Assembly,
                CapabilityQueryOperation.SelftestRoutes,
                EducationalSelftestExecution.Engine,
                static () =>
                {
                    StrictNormalMathProviderAdmission provider =
                        StrictNormalMathProviderAdmission.AssessExecutionEnvironment();
                    return provider.PredicateValue ? null : provider.Refusal;
                },
                static error =>
                    error is StrictScalarSemanticsNotSupportedException strictError
                        ? StrictNormalMathProviderAdmission.FromAssessmentForComposition(strictError.Assessment).Refusal
                        : null,
                static error => error is NonFiniteException or OperatorException or OptimizerException,
                (error, started) =>
                    GraphOperationReport.StateFailure(request, requestSha256, plan, execution, error, started, null),
                AdmittedRequestExecution.PublishReport,
                static () => GraphOperationReport.Provenance(),
                readResource
            )
        );
    }

    internal static EngineReport ExecutePrepared(
        EngineRequest request,
        string requestSha256,
        DeclaredSelftestRoster roster,
        Func<string, byte[]> read,
        Func<ExecutionConfiguration, ComparisonSequence<ElementaryRouteBinding>> bindings,
        ElementaryEnvelopeCatalog catalog,
        Action? numericalStarted = null
    )
    {
        return SelftestOperationOrchestrator.ExecutePrepared(
            request,
            requestSha256,
            roster,
            EducationalSelftestExecution.Engine,
            read,
            bindings,
            catalog,
            GraphOperationReport.Provenance(),
            numericalStarted
        );
    }
}
