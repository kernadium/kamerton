using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner.Artifact;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Gradient;
using Kamerton.Optimized.Runner.Snapshot;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Session;
using Kamerton.SnapshotArtifacts;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Optimized.Runner.Forward;

/// <summary>
/// Ordinary dotnet_optimized forward with independently optional loss and authenticated retained-cache publication.
/// </summary>
internal static class OptimizedForwardOperation
{
    internal static int Execute(OptimizedRunnerDispatchRequest dispatch)
    {
        return Execute(dispatch, SnapshotProducer.ReadActual);
    }

    internal static int Execute(
        OptimizedRunnerDispatchRequest dispatch,
        Func<SnapshotSourceContext?, JsonElement> readProducer
    )
    {
        try
        {
            ConfigurationRecord configuration = OptimizedForwardRequest.Admit(dispatch.Request);
            return configuration.ExecutionConfiguration.StorageDtype == "bf16"
                ? Run<BFloat16>(dispatch, configuration, readProducer)
                : Run<float>(dispatch, configuration, readProducer);
        }
        catch (KernelException error) when (error.Code == KernelException.SimdUnavailable)
        {
            return Failure(dispatch, error);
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
                        or OutOfMemoryException
            )
        {
            return Failure(dispatch, error);
        }
    }

    private static int Run<TStorage>(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        Func<SnapshotSourceContext?, JsonElement> readProducer
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        EngineRequest request = dispatch.Request;
        string path = dispatch.Invocation.RequestPath;
        Dictionary<string, ArtifactReference> inputs = request.Inputs.ToDictionary(
            input => input.Name,
            StringComparer.Ordinal
        );
        if (ForwardSequenceContract.IsSequence(request))
        {
            return RunSequence<TStorage>(dispatch, configuration);
        }
        OptimizedParameterRegistry parameters = OptimizedParameterAuthority.ReadGraph(dispatch, configuration);

        TensorViewBinding input = OptimizedForwardInputs.Batch<TStorage>(path, inputs["input"], configuration);
        TensorViewBinding? target = inputs.TryGetValue("target", out ArtifactReference? targetArtifact)
            ? OptimizedForwardInputs.Batch<TStorage>(path, targetArtifact, configuration)
            : null;
        bool retainCache = request.ExpectedOutputs.Any(output => output.Name == "activation_cache");
        JsonElement? producer = retainCache ? readProducer(dispatch.Invocation.SourceContext) : null;
        SnapshotVersions? versions = retainCache ? SnapshotVersions.ReadEmbedded() : null;
        OptimizedGraphEngine<TStorage> owner = new(configuration, parameters);
        OptimizedExecutionForwardResult<TStorage> forward = OptimizedExecution<TStorage>.RunForward(
            owner,
            configuration.WorkloadConfiguration!,
            input,
            inputs["input"].Sha256,
            target,
            retainCache
        );
        Publish(dispatch, configuration, parameters, inputs["input"], owner, forward, producer, versions);
        return ProtocolConstants.SuccessExitCode;
    }

    /// <summary>Stages every declared output of one completed forward and commits the success report.</summary>
    private static void Publish<TStorage>(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        OptimizedParameterRegistry parameters,
        ArtifactReference inputArtifact,
        OptimizedGraphEngine<TStorage> owner,
        OptimizedExecutionForwardResult<TStorage> forward,
        JsonElement? producer,
        SnapshotVersions? versions
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        EngineRequest request = dispatch.Request;
        using ArtifactPublicationTransaction transaction = new(
            dispatch.PublicationPlan,
            new FileSystemStagedArtifactStore()
        );
        List<ArtifactReference> outputs = [];
        List<JsonElement> snapshots = [];
        foreach (OutputDeclaration output in request.ExpectedOutputs)
        {
            if (output.Name == "activation_cache")
            {
                SnapshotPayload payload = SnapshotPublication.Stage(
                    transaction,
                    output.Name,
                    owner.ExportActivationCache(
                        configuration.WorkloadConfiguration!,
                        forward.ActivationCache!,
                        inputArtifact.Sha256
                    )
                );
                outputs.Add(payload.Artifact);
                snapshots.Add(
                    OptimizedGradientSnapshotBinding.Forward(
                        dispatch,
                        configuration,
                        parameters,
                        inputArtifact,
                        payload,
                        producer!.Value,
                        versions!
                    )
                );
                continue;
            }

            outputs.Add(
                output.Name == "output"
                    ? OptimizedForwardOutputs.Stage(transaction, output.Name, forward.Output)
                    : OptimizedForwardOutputs.Stage(transaction, output.Name, FloatTensor.Scalar(forward.Loss!.Value))
            );
        }

        transaction.Commit(
            Report(
                dispatch,
                ProtocolConstants.SuccessStatus,
                ProtocolConstants.SuccessExitCode,
                outputs,
                snapshots: snapshots
            )
        );
    }

    private static int RunSequence<TStorage>(OptimizedRunnerDispatchRequest dispatch, ConfigurationRecord configuration)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        IReadOnlyList<ArtifactReference> sources = ForwardSequenceContract.OrderedInputs(dispatch.Request);
        int count = ForwardSequenceContract.ForwardCount(
            dispatch.Request,
            dispatch.Invocation.RequestPath,
            sources.Count
        );
        using OptimizedPreparedForwardSession<TStorage> prepared = new(dispatch, configuration, count);
        prepared.Run(count);
        prepared.Publish();
        return ProtocolConstants.SuccessExitCode;
    }

    internal static (IOrdinarySessionOperation Operation, Func<Exception, int> Failure) PrepareSession(
        OptimizedRunnerDispatchRequest dispatch,
        int declaredWork
    )
    {
        ConfigurationRecord configuration = OptimizedForwardRequest.Admit(dispatch.Request);
        if (!ForwardSequenceContract.IsSequence(dispatch.Request))
        {
            throw new ArgumentException("A forward session requires its authenticated ordinary input cycle and count.");
        }
        int count = ForwardSequenceContract.SessionWorkLimit(
            dispatch.Request,
            dispatch.Invocation.RequestPath,
            ForwardSequenceContract.OrderedInputs(dispatch.Request).Count
        );
        OrdinarySessionExecution.RequireAllowance(
            "forward",
            declaredWork,
            count,
            OrdinarySessionCompletionPolicy.PositivePrefixWithinLimit
        );
        return configuration.ExecutionConfiguration.StorageDtype == "bf16"
            ? PrepareTyped<BFloat16>(dispatch, configuration, count)
            : PrepareTyped<float>(dispatch, configuration, count);
    }

    private static (IOrdinarySessionOperation Operation, Func<Exception, int> Failure) PrepareTyped<TStorage>(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        int count
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedPreparedForwardSession<TStorage> prepared = new(dispatch, configuration, count);
        return (prepared, prepared.Failure);
    }

    internal static int Failure(OptimizedRunnerDispatchRequest dispatch, Exception error)
    {
        if (error is KernelException { Code: KernelException.SimdUnavailable })
        {
            CapabilityPredicateRegistration registration =
                CapabilityRegistry.DotNetOptimizedVectorInstructionRoutePresent;
            OptimizedAdmittedRequestExecution.PublishReport(
                dispatch.PublicationPlan,
                Report(
                    dispatch,
                    ProtocolConstants.CapabilityRefusedStatus,
                    ProtocolConstants.CapabilityRefusedExitCode,
                    [],
                    refusal: new CapabilityRefusal(
                        registration.UnsupportedReasonCode,
                        error.Message,
                        registration.PredicateId,
                        false
                    )
                )
            );
            return ProtocolConstants.CapabilityRefusedExitCode;
        }
        (string status, int code, string reason) = Classify(error);
        OptimizedAdmittedRequestExecution.PublishReport(
            dispatch.PublicationPlan,
            Report(dispatch, status, code, [], new ProtocolError(reason, error.Message))
        );
        return code;
    }

    private static (string Status, int Code, string Reason) Classify(Exception error)
    {
        return error switch
        {
            MaterializationCapacityException or OutOfMemoryException => (
                ProtocolConstants.FailedStatus,
                ProtocolConstants.FailedExitCode,
                "allocation_failed"
            ),
            NonFiniteException or KernelException { Code: KernelException.NonFinite } => (
                ProtocolConstants.NonFiniteStatus,
                ProtocolConstants.NonFiniteExitCode,
                "non_finite"
            ),
            ArgumentException or OverflowException => (
                ProtocolConstants.UsageOrConfigurationErrorStatus,
                ProtocolConstants.UsageOrConfigurationErrorExitCode,
                "invalid_request_or_configuration"
            ),
            InvalidOperationException => (
                ProtocolConstants.FailedStatus,
                ProtocolConstants.FailedExitCode,
                "forward_failed_after_admission"
            ),
            _ => (
                ProtocolConstants.IoOrFormatErrorStatus,
                ProtocolConstants.IoOrFormatErrorExitCode,
                "invalid_forward_artifact"
            ),
        };
    }

    internal static EngineReport Report(
        OptimizedRunnerDispatchRequest dispatch,
        string status,
        int code,
        IReadOnlyList<ArtifactReference> outputs,
        ProtocolError? error = null,
        CapabilityRefusal? refusal = null,
        IReadOnlyList<JsonElement>? snapshots = null
    )
    {
        JsonElement provenance = JsonSerializer.SerializeToElement(
            new
            {
                snapshots = snapshots ?? [],
                train_steps = Array.Empty<object>(),
                selftest = (string?)null,
                update_evidence = (string?)null,
                source_state_configuration_sha256 = (string?)null,
            }
        );
        EngineRequest request = dispatch.Request;
        return new EngineReport(
            ProtocolConstants.ContractId,
            request.RequestId,
            dispatch.RequestSha256,
            request.Verb,
            status,
            code,
            request.RequestedExecution,
            dispatch.Execution,
            request.Inputs,
            outputs,
            refusal,
            error,
            null,
            provenance
        );
    }
}
