using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Runner.Artifact;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Runner.Snapshot;
using Kamerton.Optimized.Runner.Training;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.RequestContracts;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.Optimized.Runner;

/// <summary>Republishes original immutable cache bytes without SIMD execution or changing producer ownership.</summary>
internal static class OptimizedDumpActivationsOperation
{
    internal static int Execute(OptimizedRunnerDispatchRequest dispatch)
    {
        try
        {
            EngineRequest request = dispatch.Request;
            DumpActivationsRequestContract.RequireEnvelope(
                request,
                OptimizedForwardRequest.AdmitConfiguration(request).WorkloadConfiguration
            );

            ActivationCacheSnapshot evidence = ActivationCacheSnapshot.Read(
                ArtifactPath.ReadAuthenticatedMetadata(
                    dispatch.Invocation.RequestPath,
                    request.Inputs.Single(input => input.Name == "activation_cache_report")
                )
            );
            evidence.RequireConsumerIdentity(
                SnapshotProducer.ReadActual(dispatch.Invocation.SourceContext),
                request.RequestedExecution,
                dispatch.Execution,
                SnapshotVersions.ReadEmbedded()
            );
            using ArtifactPublicationTransaction transaction = new(
                dispatch.PublicationPlan,
                new FileSystemStagedArtifactStore()
            );
            ArtifactReference artifact = request.Inputs.Single(input => input.Name == "activation_cache");
            using SnapshotArtifactSource source = evidence.Authenticate(
                ArtifactPath.OpenRetainedInput(dispatch.Invocation.RequestPath, artifact),
                artifact
            );
            SnapshotPayload payload = source.BindStagedCopy(
                transaction.StageOutput("activation_cache", source.Source, source.ByteCount)
            );
            transaction.Commit(
                OptimizedTrainingReport.Create(
                    dispatch,
                    ProtocolConstants.SuccessStatus,
                    0,
                    [payload.Artifact],
                    snapshots: [evidence.Snapshot]
                )
            );
            return 0;
        }
        catch (Exception error)
            when (error
                    is ArgumentException
                        or IOException
                        or InvalidDataException
                        or JsonException
                        or UnauthorizedAccessException
                        or OverflowException
                        or InvalidOperationException
            )
        {
            return OptimizedTrainingReport.Failure(dispatch, error, numericalExecutionStarted: false);
        }
    }
}
