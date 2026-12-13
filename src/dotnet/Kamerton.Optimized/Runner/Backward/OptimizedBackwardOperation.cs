using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner.Artifact;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Runner.Gradient;
using Kamerton.Optimized.Runner.Snapshot;
using Kamerton.Optimized.Runner.Training;
using Kamerton.RunnerSupport;
using Kamerton.SnapshotArtifacts;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Optimized.Runner.Backward;

/// <summary>One private optimized graph forward/backward, followed by existing atomic gradient publication.</summary>
internal static class OptimizedBackwardOperation
{
    internal static int Execute(OptimizedRunnerDispatchRequest dispatch)
    {
        bool started = false;
        try
        {
            ConfigurationRecord configuration = OptimizedBackwardRequest.Admit(dispatch.Request);
            return OptimizedAdmittedRequestExecution.HasUnactivatedDiagnosticCapture(dispatch.Request)
                    ? OptimizedAdmittedRequestExecution.PublishNotImplemented(dispatch)
                : configuration.ExecutionConfiguration.StorageDtype == "bf16"
                    ? Run<BFloat16>(dispatch, configuration, ref started)
                : Run<float>(dispatch, configuration, ref started);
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
            )
        {
            return OptimizedTrainingReport.Failure(dispatch, error, started);
        }
    }

    private static int Run<TStorage>(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        ref bool started
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        Dictionary<string, ArtifactReference> inputs = dispatch.Request.Inputs.ToDictionary(
            input => input.Name,
            StringComparer.Ordinal
        );
        string path = dispatch.Invocation.RequestPath;
        OptimizedParameterRegistry parameters = OptimizedParameterAuthority.ReadGraph(dispatch, configuration);
        TensorViewBinding target = OptimizedForwardInputs.Batch<TStorage>(path, inputs["target"], configuration);
        JsonElement producer = SnapshotProducer.ReadActual(dispatch.Invocation.SourceContext);
        SnapshotVersions versions = SnapshotVersions.ReadEmbedded();
        OptimizedGraphEngine<TStorage> owner;
        OptimizedActivationCache<TStorage> cache;
        ArtifactReference inputArtifact;
        if (dispatch.Request.Verb == "backward-from-cache")
        {
            (owner, cache, inputArtifact) = OptimizedActivationCacheAdmission.Read<TStorage>(
                dispatch,
                configuration,
                parameters,
                producer,
                versions
            );
            parameters = owner.Parameters;
            started = true;
        }
        else
        {
            inputArtifact = inputs["input"];
            TensorViewBinding input = OptimizedForwardInputs.Batch<TStorage>(path, inputArtifact, configuration);
            owner = new(configuration, parameters);
            started = true;
            cache = owner.Forward(configuration.WorkloadConfiguration!, input, inputArtifact.Sha256).ActivationCache;
        }

        OptimizedGraphBackwardResult<TStorage> backward;
        try
        {
            backward = owner.Backward(configuration.WorkloadConfiguration!, cache, target, inputArtifact.Sha256);
        }
        finally
        {
            // The ordinary invocation never exposes partially consumed native intermediates after numerical work
            // begins.
            owner.InvalidateActivationCache();
        }
        using ArtifactPublicationTransaction transaction = new(
            dispatch.PublicationPlan,
            new FileSystemStagedArtifactStore()
        );
        List<ArtifactReference> outputs = [];
        List<JsonElement> snapshots = [];
        foreach (OutputDeclaration output in dispatch.Request.ExpectedOutputs)
        {
            SnapshotPayload payload = OptimizedTrainingOutputs.StageBackward(transaction, output.Name, backward);
            outputs.Add(payload.Artifact);
            if (output.Name == "gradient_snapshot")
            {
                snapshots.Add(
                    OptimizedGradientSnapshotBinding.Create(
                        dispatch,
                        configuration,
                        parameters,
                        inputArtifact,
                        inputs["target"],
                        payload,
                        producer,
                        versions
                    )
                );
            }
        }

        transaction.Commit(
            OptimizedTrainingReport.Create(dispatch, ProtocolConstants.SuccessStatus, 0, outputs, snapshots: snapshots)
        );
        return 0;
    }
}
