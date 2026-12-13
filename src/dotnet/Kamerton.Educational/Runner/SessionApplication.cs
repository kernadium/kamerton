using System;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Train;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.Session;
using Kamerton.SnapshotArtifacts;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Runner;

/// <summary>
/// Ordinary dotnet_educational session control with the same exact request, input admission and native state owners.
/// </summary>
internal static class SessionApplication
{
    private static readonly OrdinarySessionCallbacks<PreparedSessionRequest> Callbacks = new(
        Admit,
        TryPublishUnimplemented,
        PrepareOperation,
        DefaultFailure,
        static error =>
            error
                is NonFiniteException
                    or OperatorException
                    or ParameterRegistryException
                    or OptimizerException
                    or GradientRegistryException
    );

    internal static int Run(string[] arguments)
    {
        return OrdinarySessionDriver.Run(arguments, Callbacks);
    }

    private static OrdinarySessionContext<PreparedSessionRequest> Admit(
        OrdinarySessionInvocation command,
        OrdinarySessionOpen opening
    )
    {
        RunnerInvocation invocation = new(command.Verb, command.RequestPath, command.ReportPath)
        {
            SourceContext = SnapshotSourceContext.Capture(),
        };
        EngineRequest request = RegisteredRunnerOperations.ParseRequest(
            new RunnerParseRequestInput(opening.RequestBytes.Span)
        );
        RunnerRequestMechanics.ValidateEnvelope(command.Verb, request);
        ArtifactPublicationPlan plan = ArtifactPath.ResolveOutputPlan(command.RequestPath, command.ReportPath, request);
        ValidatedExecutionConfiguration execution = RunnerApplication.ValidateOperation(
            request,
            TrainAdmissionMode.OrdinarySession
        );
        ArtifactPath.AuthenticateInputs(command.RequestPath, request);
        PreparedSessionRequest prepared = new(invocation, request, opening.RequestSha256, plan, execution);
        return new OrdinarySessionContext<PreparedSessionRequest>(prepared, invocation.SourceContext, request, plan);
    }

    private static int? TryPublishUnimplemented(PreparedSessionRequest prepared)
    {
        return
            prepared.Request.Verb == "train"
            && AdmittedRequestExecution.HasUnactivatedDiagnosticCapture(prepared.Request)
            ? AdmittedRequestExecution.PublishNotImplemented(
                prepared.Request,
                prepared.RequestSha256,
                prepared.Plan,
                prepared.Execution
            )
            : null;
    }

    private static PreparedOrdinarySession PrepareOperation(
        OrdinarySessionOpen opening,
        PreparedSessionRequest prepared
    )
    {
        (IOrdinarySessionOperation operation, Func<Exception, int> failure) =
            prepared.Request.Verb == "train"
                ? TrainOperation.PrepareSession(
                    prepared.Invocation,
                    prepared.Request,
                    prepared.RequestSha256,
                    prepared.Plan,
                    prepared.Execution,
                    opening.WorkLimit
                )
                : ForwardOperation.PrepareSession(
                    prepared.Invocation,
                    prepared.Request,
                    prepared.RequestSha256,
                    prepared.Plan,
                    prepared.Execution,
                    opening.WorkLimit
                );
        return new PreparedOrdinarySession(operation, failure);
    }

    private static int DefaultFailure(PreparedSessionRequest prepared, Exception error)
    {
        return prepared.Request.Verb == "train"
            ? GraphOperationReport.StateFailure(
                prepared.Request,
                prepared.RequestSha256,
                prepared.Plan,
                prepared.Execution,
                error,
                false,
                null
            )
            : ForwardOperation.Failure(
                prepared.Request,
                prepared.RequestSha256,
                prepared.Plan,
                prepared.Execution,
                error
            );
    }
}

internal sealed record PreparedSessionRequest(
    RunnerInvocation Invocation,
    EngineRequest Request,
    string RequestSha256,
    ArtifactPublicationPlan Plan,
    ValidatedExecutionConfiguration Execution
);
