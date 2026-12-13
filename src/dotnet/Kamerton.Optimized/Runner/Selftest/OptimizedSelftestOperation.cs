using System;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Diagnostics;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner.Capability;
using Kamerton.Optimized.Runner.Training;
using Kamerton.RunnerSupport.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Optimized.Runner.Selftest;

/// <summary>Prepared engine-owned selftest operation; public dispatch remains held for the stamped bundle.</summary>
internal static class OptimizedSelftestOperation
{
    internal static int Execute(OptimizedRunnerDispatchRequest dispatch, Func<string, byte[]>? readResource = null)
    {
        return SelftestOperationOrchestrator.Execute(
            new SelftestOperationRequest(
                dispatch.Request,
                dispatch.RequestSha256,
                dispatch.PublicationPlan,
                typeof(OptimizedSelftestOperation).Assembly,
                OptimizedCapabilityQueryOperation.SelftestRoutes,
                OptimizedSelftestExecution.Engine,
                static () =>
                {
                    StrictNormalMathProviderAdmission provider =
                        StrictNormalMathProviderAdmission.AssessExecutionEnvironment();
                    return provider.PredicateValue ? null : provider.Refusal;
                },
                static error => error is StrictNormalMathProviderRefusedException refused ? refused.Refusal : null,
                static error => error is NonFiniteException or KernelException or OptimizerException,
                (error, started) => OptimizedTrainingReport.Failure(dispatch, error, started),
                OptimizedAdmittedRequestExecution.PublishReport,
                static () => OptimizedTrainingReport.Provenance(),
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
            OptimizedSelftestExecution.Engine,
            read,
            bindings,
            catalog,
            OptimizedTrainingReport.Provenance(),
            numericalStarted
        );
    }
}
