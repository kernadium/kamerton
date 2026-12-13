using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Text.Json;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner.Training;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.RequestContracts;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Optimized.Runner.Train;

/// <summary>Runs each admitted pair through the existing native transaction, then publishes one final state.</summary>
internal static class OptimizedTrainOperation
{
    internal static int Execute(OptimizedRunnerDispatchRequest dispatch, Action? beforePublication = null)
    {
        bool started = false;
        string? sourceStateConfigurationSha256 = null;
        try
        {
            OptimizedTrainRequest contract = OptimizedTrainRequest.Admit(dispatch.Request);
            return OptimizedAdmittedRequestExecution.HasUnactivatedDiagnosticCapture(dispatch.Request)
                    ? OptimizedAdmittedRequestExecution.PublishNotImplemented(dispatch)
                : contract.Configuration.ExecutionConfiguration.StorageDtype == "bf16"
                    ? Run<BFloat16>(
                        dispatch,
                        contract,
                        ref started,
                        ref sourceStateConfigurationSha256,
                        beforePublication
                    )
                : Run<float>(dispatch, contract, ref started, ref sourceStateConfigurationSha256, beforePublication);
        }
        catch (Exception error)
            when (error
                    is ArgumentException
                        or NonFiniteException
                        or IOException
                        or InvalidDataException
                        or JsonException
                        or UnauthorizedAccessException
                        or OverflowException
                        or InvalidOperationException
                        or KeyNotFoundException
                        or OptimizerException
                        or OutOfMemoryException
            )
        {
            return OptimizedTrainingReport.Failure(dispatch, error, started, sourceStateConfigurationSha256);
        }
    }

    internal static (IOrdinarySessionOperation Operation, Func<Exception, int> Failure) PrepareSession(
        OptimizedRunnerDispatchRequest dispatch,
        int declaredWork
    )
    {
        OptimizedTrainRequest contract = OptimizedTrainRequest.Admit(
            dispatch.Request,
            mode: TrainAdmissionMode.OrdinarySession
        );
        TrainSessionAllowance allowance = TrainSessionAllowance.ResolveSession(
            dispatch.Request,
            dispatch.Invocation.RequestPath,
            contract.RequestContract,
            declaredWork
        );
        return contract.Configuration.ExecutionConfiguration.StorageDtype == "bf16"
            ? PrepareTyped<BFloat16>(dispatch, contract, allowance)
            : PrepareTyped<float>(dispatch, contract, allowance);
    }

    private static (IOrdinarySessionOperation Operation, Func<Exception, int> Failure) PrepareTyped<TStorage>(
        OptimizedRunnerDispatchRequest dispatch,
        OptimizedTrainRequest contract,
        TrainSessionAllowance allowance
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedPreparedTrainSession<TStorage> prepared = new(dispatch, contract, allowance);
        return (prepared, prepared.Failure);
    }

    private static int Run<TStorage>(
        OptimizedRunnerDispatchRequest dispatch,
        OptimizedTrainRequest contract,
        ref bool started,
        ref string? sourceStateConfigurationSha256,
        Action? beforePublication
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        using OptimizedPreparedTrainSession<TStorage> prepared = new(
            dispatch,
            contract,
            TrainSessionAllowance.ExactPrefix(contract.Steps.Count)
        );
        sourceStateConfigurationSha256 = prepared.SourceStateConfigurationSha256;
        started = true;
        prepared.Run(prepared.WorkLimit);
        // The internal fault seam runs once outside native steps; ordinary dispatch leaves it null.
        beforePublication?.Invoke();
        prepared.Publish();
        return 0;
    }
}

internal sealed record OptimizedPreparedTrainPair(
    TrainInputPair References,
    TensorViewBinding Input,
    TensorViewBinding Target
);
