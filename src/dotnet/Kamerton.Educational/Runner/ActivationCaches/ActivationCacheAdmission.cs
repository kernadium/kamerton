using System.Globalization;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner.ActivationCaches;

/// <summary>Authenticates the complete producer join before constructing private native cache authority.</summary>
internal static class ActivationCacheAdmission
{
    internal static (ActivationCache Cache, ArtifactReference Input, ParameterRegistry Parameters) Read(
        RunnerInvocation invocation,
        EngineRequest request,
        AdmittedConfiguration configuration,
        ValidatedExecutionConfiguration execution,
        ParameterRegistry parameters,
        JsonElement producer,
        SnapshotVersions versions
    )
    {
        ActivationCacheSnapshot evidence = ActivationCacheProducerReport.Read(
            invocation.RequestPath,
            request.Inputs.Single(input => input.Name == "activation_cache_report"),
            request
        );
        parameters = parameters.RestoreGeneration(
            ParameterGenerationId.Parse(evidence.Snapshot.GetProperty("parameter_generation_id").GetString()!)
        );
        ArtifactReference artifact = request.Inputs.Single(input => input.Name == "activation_cache");
        ArtifactReference produced = evidence.Report.Outputs.Single(output => output.Name == "activation_cache");
        SnapshotJson.RequireEqual(
            GraphSnapshotBinding.ContentIdentity(artifact),
            GraphSnapshotBinding.ContentIdentity(produced),
            "producer output and supplied cache"
        );
        SnapshotJson.RequireEqual(
            GraphSnapshotBinding.ContentIdentity(request.Inputs.Single(input => input.Name == "parameters")),
            GraphSnapshotBinding.ContentIdentity(evidence.Report.Inputs.Single(input => input.Name == "parameters")),
            "producer input and supplied parameters"
        );
        BatchIdentity batch = BatchIdentity.Parse(evidence.Input.Sha256);
        ulong byteCount = ulong.Parse(artifact.ByteCount, CultureInfo.InvariantCulture);
        uint recordCount = checked(
            (uint)
                ActivationCacheLayout.Records(configuration, execution, parameters.ParameterGenerationId, batch).Length
        );
        using SnapshotArtifactSource source = evidence.Authenticate(
            ArtifactPath.OpenRetainedInput(invocation.RequestPath, artifact),
            artifact,
            new TensorPackResourceBudget(byteCount, recordCount, byteCount)
        );
        JsonElement expected = GraphSnapshotBinding.Forward(
            configuration,
            request,
            execution,
            new EducationalExecutionSnapshot(parameters, null, null),
            evidence.Input,
            new SnapshotPayload(artifact, source.Inventory),
            producer,
            versions
        );
        SnapshotJson.RequireProducerIdentity(evidence.Snapshot.GetProperty("producer_identity"), producer);
        foreach (JsonProperty property in expected.EnumerateObject())
        {
            if (property.Name != "producer_identity")
            {
                SnapshotJson.RequireEqual(evidence.Snapshot.GetProperty(property.Name), property.Value, property.Name);
            }
        }

        // Re-read the same retained handle with full SHA/CRC validation; no report path is trusted as graph data.
        source.Source.Position = 0;
        ActivationCache cache = ActivationCacheArtifacts.Restore(
            configuration,
            execution,
            parameters.ParameterGenerationId,
            batch,
            source.Source,
            byteCount,
            artifact.Sha256
        );
        return (cache, evidence.Input, parameters);
    }
}
