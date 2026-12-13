using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.RunnerSupport.RequestContracts;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Runner.Gradient;

/// <summary>
/// Joins independently decoded gradient bytes, source generation and complete configuration before any optimizer work.
/// </summary>
internal static class OptimizedGradientSnapshotAdmission
{
    internal static (OptimizedGradientRegistry Gradients, OptimizedPhaseIdentity Phase) Read(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        OptimizedParameterRegistry parameters
    )
    {
        EngineRequest request = dispatch.Request;
        (EngineReport report, JsonElement snapshot) = OptimizedGradientProducerReport.Read(
            dispatch.Invocation.RequestPath,
            Single(request.Inputs, "gradient_snapshot_report")
        );
        ArtifactReference artifact = Single(request.Inputs, "gradient_snapshot");
        SnapshotJson.RequireEqual(
            OptimizedPhaseIdentity.Content(artifact),
            OptimizedPhaseIdentity.Content(Single(report.Outputs, "gradient_snapshot")),
            "producer gradient output"
        );
        SnapshotJson.RequireEqual(
            OptimizedPhaseIdentity.Content(Single(request.Inputs, "parameters")),
            OptimizedPhaseIdentity.Content(Single(report.Inputs, "parameters")),
            "producer parameters"
        );
        JsonElement inputs = snapshot.GetProperty("input_artifact_identities");
        if (inputs.GetArrayLength() != 1 || inputs[0].GetProperty("name").GetString() != "input")
        {
            throw new ArgumentException("Gradient snapshot requires its one original graph input identity.");
        }

        ArtifactReference input =
            report.Verb == "backward-from-cache" ? FromContent(inputs[0]) : Single(report.Inputs, "input");
        ArtifactReference target = Single(report.Inputs, "target");
        ForwardRequestContract.RequireTensorPack(input.ContractId, input.MediaType);
        ForwardRequestContract.RequireTensorPack(target.ContractId, target.MediaType);
        SnapshotJson.RequireEqual(
            snapshot.GetProperty("producer_identity").GetProperty("implementation"),
            JsonSerializer.SerializeToElement(
                new
                {
                    projection_id = "csharp_dotnet",
                    family_id = "dotnet_optimized",
                    engine_id = "dotnet_optimized",
                    registered = true,
                }
            ),
            "producer implementation"
        );
        ulong byteCount = ulong.Parse(artifact.ByteCount, CultureInfo.InvariantCulture);
        string directory = Path.GetDirectoryName(Path.GetFullPath(dispatch.Invocation.RequestPath))!;
        using FileStream source = File.OpenRead(Path.GetFullPath(artifact.Path, directory));
        TensorPackResourceBudget budget = new(byteCount, checked((uint)parameters.Count), byteCount);
        JsonElement inventory = SnapshotTensorArtifacts.ReadInventory(source, byteCount, artifact.Sha256, budget);
        JsonElement expected = OptimizedGradientSnapshotBinding.Create(
            dispatch,
            configuration,
            parameters,
            input,
            target,
            new SnapshotPayload(artifact, inventory),
            snapshot.GetProperty("producer_identity"),
            SnapshotVersions.ReadEmbedded(),
            report.Verb
        );
        SnapshotJson.RequireEqual(snapshot, expected, "gradient snapshot");
        source.Position = 0;
        OptimizedGradientRecordSink sink = new(parameters);
        TensorPackCodec.ReadTensorPack(source, byteCount, artifact.Sha256, budget, sink);
        return (
            sink.Capture(),
            new OptimizedPhaseIdentity(
                ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration)),
                input,
                target,
                Single(request.Inputs, "freeze_selection")
            )
        );
    }

    private static ArtifactReference FromContent(JsonElement content)
    {
        // The phase identity never opens this path: original input bytes are not an apply-optimizer input.
        return new ArtifactReference(
            content.GetProperty("name").GetString()!,
            content.GetProperty("contract_id").GetString()!,
            content.GetProperty("media_type").GetString()!,
            "unconsumed-source-input",
            content.GetProperty("byte_count").GetString()!,
            content.GetProperty("sha256").GetString()!
        );
    }

    private static ArtifactReference Single(IReadOnlyList<ArtifactReference> artifacts, string name)
    {
        ArtifactReference[] matching = [.. artifacts.Where(artifact => artifact.Name == name)];
        return matching.Length == 1
            ? matching[0]
            : throw new ArgumentException("Producer requires exactly one " + name + ".");
    }
}
