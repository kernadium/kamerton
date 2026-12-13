using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Runner.Train;
using Kamerton.Optimized.Runner.Training;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.RequestContracts;
using Kamerton.RunnerSupport.Session;
using Kamerton.SnapshotArtifacts;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Optimized.Runner;

/// <summary>
/// Ordinary dotnet_optimized load-once doorway over the same request admission and native train/predict owners.
/// </summary>
internal static class OptimizedSessionApplication
{
    internal static int Run(string[] arguments, Func<MaterializationLimit?>? queryLimit)
    {
        OrdinarySessionCallbacks<OptimizedRunnerDispatchRequest> callbacks = new(
            (command, opening) => Admit(command, opening, queryLimit),
            TryPublishUnimplemented,
            PrepareOperation,
            DefaultFailure,
            static error =>
                error
                    is NonFiniteException
                        or OptimizerException
                        or KeyNotFoundException
                        or KernelException { Code: KernelException.SimdUnavailable }
        );
        return OrdinarySessionDriver.Run(arguments, callbacks);
    }

    private static OrdinarySessionContext<OptimizedRunnerDispatchRequest> Admit(
        OrdinarySessionInvocation command,
        OrdinarySessionOpen opening,
        Func<MaterializationLimit?>? queryLimit
    )
    {
        RunnerInvocation invocation = new(command.Verb, command.RequestPath, command.ReportPath)
        {
            SourceContext = SnapshotSourceContext.Capture(),
        };
        EngineRequest request = OptimizedRegisteredRunnerOperations.ParseRequest(
            new RunnerParseRequestInput(opening.RequestBytes.Span)
        );
        RunnerRequestMechanics.ValidateEnvelope(command.Verb, request);
        ArtifactPublicationPlan plan = ArtifactPath.ResolveOutputPlan(command.RequestPath, command.ReportPath, request);
        ExecutionConfiguration execution = RunnerApplication.ValidateOperation(
            request,
            queryLimit,
            TrainAdmissionMode.OrdinarySession
        );
        RunnerApplication.ValidateForwardSequenceInputs(invocation, request, queryLimit, persistentSession: true);
        ArtifactPath.AuthenticateInputs(command.RequestPath, request);
        OptimizedRunnerDispatchRequest dispatch = new(invocation, request, opening.RequestSha256, plan, execution);
        return new OrdinarySessionContext<OptimizedRunnerDispatchRequest>(
            dispatch,
            invocation.SourceContext,
            request,
            plan
        );
    }

    private static int? TryPublishUnimplemented(OptimizedRunnerDispatchRequest dispatch)
    {
        return
            dispatch.Request.Verb == "train"
            && OptimizedAdmittedRequestExecution.HasUnactivatedDiagnosticCapture(dispatch.Request)
            ? OptimizedAdmittedRequestExecution.PublishNotImplemented(dispatch)
            : null;
    }

    private static PreparedOrdinarySession PrepareOperation(
        OrdinarySessionOpen opening,
        OptimizedRunnerDispatchRequest dispatch
    )
    {
        (IOrdinarySessionOperation operation, Func<Exception, int> failure) =
            dispatch.Request.Verb == "train"
                ? OptimizedTrainOperation.PrepareSession(dispatch, opening.WorkLimit)
                : OptimizedForwardOperation.PrepareSession(dispatch, opening.WorkLimit);
        return new PreparedOrdinarySession(operation, failure);
    }

    private static int DefaultFailure(OptimizedRunnerDispatchRequest dispatch, Exception error)
    {
        return dispatch.Request.Verb == "train"
            ? OptimizedTrainingReport.Failure(dispatch, error, false, null)
            : OptimizedForwardOperation.Failure(dispatch, error);
    }
}
