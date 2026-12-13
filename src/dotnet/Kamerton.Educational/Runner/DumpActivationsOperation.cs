using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Snapshot;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.RequestContracts;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.Educational.Runner;

/// <summary>
/// Republishes original immutable cache bytes; this operation neither executes nor becomes their producer.
/// </summary>
internal static class DumpActivationsOperation
{
    internal static int Execute(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution
    )
    {
        try
        {
            DumpActivationsRequestContract.RequireEnvelope(
                request,
                ForwardRequestContract.AdmitConfiguration(request).WorkloadConfiguration
            );
            ActivationCacheSnapshot evidence = ActivationCacheSnapshot.Read(
                ArtifactPath.ReadAuthenticatedMetadata(
                    invocation.RequestPath,
                    request.Inputs.Single(input => input.Name == "activation_cache_report")
                )
            );
            evidence.RequireConsumerIdentity(
                SnapshotProducer.ReadActual(invocation.SourceContext),
                request.RequestedExecution,
                ExecutionConfigurationMapper.ToProtocol(execution),
                SnapshotVersions.ReadEmbedded()
            );
            using ArtifactPublicationTransaction transaction = new(plan, new FileSystemStagedArtifactStore());
            ArtifactReference artifact = request.Inputs.Single(input => input.Name == "activation_cache");
            using SnapshotArtifactSource source = evidence.Authenticate(
                ArtifactPath.OpenRetainedInput(invocation.RequestPath, artifact),
                artifact
            );
            SnapshotPayload payload = source.BindStagedCopy(
                transaction.StageOutput("activation_cache", source.Source, source.ByteCount)
            );
            transaction.Commit(
                GraphOperationReport.Create(
                    request,
                    requestSha256,
                    execution,
                    ProtocolConstants.SuccessStatus,
                    0,
                    [payload.Artifact],
                    null,
                    [evidence.Snapshot]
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
            (string status, int code, string reason) = GraphOperationReport.Classify(error, "cache");
            AdmittedRequestExecution.PublishReport(
                plan,
                GraphOperationReport.Create(
                    request,
                    requestSha256,
                    execution,
                    status,
                    code,
                    [],
                    new ProtocolError(reason, error.Message)
                )
            );
            return code;
        }
    }
}
