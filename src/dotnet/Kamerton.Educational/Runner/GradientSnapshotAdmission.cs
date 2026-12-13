using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.RunnerSupport.Admission;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner;

/// <summary>Admits actual producer-bound FP32 gradients without running any graph phase.</summary>
internal static class GradientSnapshotAdmission
{
    internal static (GradientRegistry Gradients, OptimizerPhaseIdentity Phase) Read(
        RunnerInvocation invocation,
        EngineRequest request,
        AdmittedConfiguration configuration,
        ValidatedExecutionConfiguration execution,
        EducationalExecution owner,
        SnapshotVersions versions
    )
    {
        EngineReport report = SnapshotProducerReport.Read(
            invocation.RequestPath,
            request.Inputs.Single(input => input.Name == "gradient_snapshot_report")
        );
        JsonElement snapshot = RequireProducer(report);
        ArtifactReference artifact = request.Inputs.Single(input => input.Name == "gradient_snapshot");
        SnapshotJson.RequireEqual(
            GraphSnapshotBinding.ContentIdentity(artifact),
            GraphSnapshotBinding.ContentIdentity(Single(report.Outputs, "gradient_snapshot")),
            "producer gradient output"
        );
        SnapshotJson.RequireEqual(
            GraphSnapshotBinding.ContentIdentity(Single(request.Inputs, "parameters")),
            GraphSnapshotBinding.ContentIdentity(Single(report.Inputs, "parameters")),
            "producer parameter input"
        );
        JsonElement input = snapshot.GetProperty("input_artifact_identities");
        if (input.GetArrayLength() != 1 || input[0].GetProperty("name").GetString() != "input")
        {
            throw new ArgumentException("Gradient snapshot requires exactly its original source input identity.");
        }

        if (report.Verb != "backward-from-cache")
        {
            SnapshotJson.RequireEqual(
                input[0],
                GraphSnapshotBinding.ContentIdentity(Single(report.Inputs, "input")),
                "producer graph input"
            );
        }

        ulong byteCount = ulong.Parse(artifact.ByteCount, CultureInfo.InvariantCulture);
        string directory = Path.GetDirectoryName(Path.GetFullPath(invocation.RequestPath))!;
        using FileStream source = File.OpenRead(Path.GetFullPath(artifact.Path, directory));
        ParameterShapePlan parameterPlan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        JsonElement inventory = SnapshotTensorArtifacts.ReadInventory(
            source,
            byteCount,
            artifact.Sha256,
            new TensorPackResourceBudget(byteCount, checked((uint)parameterPlan.Count), byteCount)
        );
        JsonElement expected = GraphSnapshotBinding.Gradient(
            configuration,
            request,
            execution,
            owner.Snapshot,
            input[0],
            Single(report.Inputs, "target"),
            new SnapshotPayload(artifact, inventory),
            snapshot.GetProperty("producer_identity"),
            versions,
            report.Verb
        );
        SnapshotJson.RequireEqual(snapshot, expected, "gradient snapshot");
        source.Position = 0;
        ForwardInputRecord[] records =
        [
            .. parameterPlan.Select(parameter => new ForwardInputRecord(
                parameter.Name.CanonicalName,
                parameter.Shape,
                ElementDType.Binary32
            )),
        ];
        Dictionary<string, TensorView> tensors = ForwardTensorInputs.Read(source, byteCount, artifact.Sha256, records);
        OptimizerPhaseIdentity phase = new(
            configuration.ConfigurationSha256,
            input[0],
            snapshot.GetProperty("target_artifact_identity"),
            GraphSnapshotBinding.ContentIdentity(Single(request.Inputs, "freeze_selection"))
        );
        return (owner.CaptureImportedGradients(tensors), phase);
    }

    private static JsonElement RequireProducer(EngineReport report)
    {
        if (report.Verb is not ("backward" or "backward-from-cache" or "train-step"))
        {
            throw new ArgumentException("Gradient evidence requires a backward-phase producer.");
        }

        if (report.Verb != "train-step")
        {
            SnapshotProducerReport.RequireGraphProvenance(report);
        }

        return AuthenticatedProducerReport.RequireGradientSnapshot(report);
    }

    private static ArtifactReference Single(IReadOnlyList<ArtifactReference> artifacts, string name)
    {
        ArtifactReference[] matching = [.. artifacts.Where(artifact => artifact.Name == name)];
        return matching.Length == 1
            ? matching[0]
            : throw new ArgumentException("Gradient producer report must contain exactly one " + name + ".");
    }
}
