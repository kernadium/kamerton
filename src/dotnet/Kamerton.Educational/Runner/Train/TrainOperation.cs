using System;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.Graph;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.RequestContracts;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Runner.Train;

/// <summary>Finite private native steps with one report-last final-state adoption boundary.</summary>
internal static class TrainOperation
{
    internal static int Execute(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution,
        Action? beforePublication = null
    )
    {
        bool numericalExecutionStarted = false;
        string? sourceStateConfigurationSha256 = null;
        try
        {
            TrainRequestContract contract = TrainRequestContract.Admit(request);
            if (AdmittedRequestExecution.HasUnactivatedDiagnosticCapture(request))
            {
                return AdmittedRequestExecution.PublishNotImplemented(request, requestSha256, plan, execution);
            }
            using PreparedTrainSession prepared = new(
                invocation,
                request,
                requestSha256,
                plan,
                execution,
                contract,
                TrainSessionAllowance.ExactPrefix(contract.Steps.Count)
            );
            sourceStateConfigurationSha256 = prepared.SourceStateConfigurationSha256;
            numericalExecutionStarted = true;
            prepared.Run(prepared.WorkLimit);
            // The internal fault seam runs once outside native steps; ordinary dispatch leaves it null.
            beforePublication?.Invoke();
            prepared.Publish();
            return ProtocolConstants.SuccessExitCode;
        }
        catch (Exception error)
            when (error
                    is ArgumentException
                        or NonFiniteException
                        or IOException
                        or InvalidDataException
                        or JsonException
                        or UnauthorizedAccessException
                        or OperatorException
                        or ParameterRegistryException
                        or OverflowException
                        or InvalidOperationException
                        or OptimizerException
                        or GradientRegistryException
                        or OutOfMemoryException
            )
        {
            return GraphOperationReport.StateFailure(
                request,
                requestSha256,
                plan,
                execution,
                error,
                numericalExecutionStarted,
                sourceStateConfigurationSha256
            );
        }
    }

    internal static (IOrdinarySessionOperation Operation, Func<Exception, int> Failure) PrepareSession(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution,
        int declaredWork
    )
    {
        TrainRequestContract contract = TrainRequestContract.Admit(request, TrainAdmissionMode.OrdinarySession);
        TrainSessionAllowance allowance = TrainSessionAllowance.ResolveSession(
            request,
            invocation.RequestPath,
            contract,
            declaredWork
        );
        PreparedTrainSession prepared = new(invocation, request, requestSha256, plan, execution, contract, allowance);
        return (prepared, prepared.Failure);
    }
}

internal sealed record PreparedTrainStep(TrainInputPair References, TensorView Input, TensorView Target);
