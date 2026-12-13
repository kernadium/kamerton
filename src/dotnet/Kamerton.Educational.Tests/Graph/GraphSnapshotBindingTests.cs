using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Runner.ActivationCaches;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Snapshot;
using Kamerton.Educational.Tests.Forward;
using Kamerton.RunnerSupport;
using Kamerton.SnapshotArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.Graph;

/// <summary>
/// Unit composition of the exact forward snapshot; producer fixtures here never assert a real executable build.
/// </summary>
public sealed class GraphSnapshotBindingTests
{
    private static readonly string[] UnitRoots = ["src/dotnet/Kamerton.Educational"];

    /// <summary>
    /// The cache's source input/configuration stay exact while its target binding remains null despite forward loss.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-cache-and-loss")]
    [InlineData(true, Label = "bf16-cache-and-loss")]
    public void ShouldBindTargetIndependentCacheWhenForwardAlsoComputesLoss(bool bfloat16)
    {
        // Given: Ordinary authenticated explicit weights/input/target and one native retained forward.
        using ForwardOperationTestContext context = new(loss: LossIdentity.MeanSquaredError, bfloat16: bfloat16);
        context.DeclareOutput("activation_cache");
        context.SaveRequest();
        string requestPath = Path.Combine(context.DirectoryPath, "request.json");
        EngineRequest request = ProtocolJson.DeserializeRequest(File.ReadAllBytes(requestPath));
        AdmittedConfiguration configuration = ForwardRequestContract.Admit(request).Configuration;
        ValidatedExecutionConfiguration execution = ExecutionConfigurationMapper.FromProtocol(
            request.RequestedExecution
        );
        Dictionary<string, ArtifactReference> inputs = request.Inputs.ToDictionary(
            artifact => artifact.Name,
            StringComparer.Ordinal
        );
        (EducationalExecution owner, EducationalExecutionForwardResult forward) = RunNativeForward(
            requestPath,
            request,
            inputs,
            configuration
        );

        // When: The native cache is privately staged and bound to the closed protocol projection before any
        // publication.
        ArtifactPublicationPlan plan = ArtifactPath.ResolveOutputPlan(requestPath, context.ReportPath, request);
        using ArtifactPublicationTransaction transaction = new(plan, new FileSystemStagedArtifactStore());
        _ = ForwardTensorArtifacts.Stage(transaction, "output", forward.Output);
        _ = ForwardTensorArtifacts.Stage(
            transaction,
            "loss",
            TensorView.AdmitContiguous([forward.Loss!.Value], new TensorShape([]), ElementDType.Binary32)
        );
        SnapshotPayload payload = SnapshotPublication.Stage(
            transaction,
            "activation_cache",
            ActivationCacheArtifacts.Capture(configuration, execution, forward.ActivationCache!)
        );
        SnapshotVersions decisions = SnapshotVersions.ReadEmbedded();
        JsonElement snapshot = GraphSnapshotBinding.Forward(
            configuration,
            request,
            execution,
            owner.Snapshot,
            inputs["input"],
            payload,
            UnitProducer(),
            decisions
        );

        // Then: All fifteen keys bind the exact numerical phase, with a target-independent cache and authenticated full
        // inventory.
        Assert.Equal(15, snapshot.EnumerateObject().Count());
        Assert.Equal(configuration.ConfigurationSha256, snapshot.GetProperty("configuration_sha256").GetString());
        Assert.Equal(
            owner.Snapshot.ParameterGenerationId.Value,
            snapshot.GetProperty("parameter_generation_id").GetString()
        );
        Assert.Equal(
            owner.Snapshot.ParameterGenerationId.Value,
            snapshot.GetProperty("parameter_fingerprint_sha256").GetString()
        );
        Assert.Equal(JsonValueKind.Null, snapshot.GetProperty("target_artifact_identity").ValueKind);
        Assert.Equal(
            inputs["input"].Sha256,
            snapshot.GetProperty("input_artifact_identities")[0].GetProperty("sha256").GetString()
        );
        Assert.False(snapshot.GetProperty("input_artifact_identities")[0].TryGetProperty("path", out _));
        Assert.Equal("forward", snapshot.GetProperty("snapshot_identity").GetProperty("producer_verb").GetString());
        Assert.Equal("activation_cache_v1", snapshot.GetProperty("snapshot_identity").GetProperty("type").GetString());
        JsonElement inventory = snapshot.GetProperty("payload_inventory_identity");
        Assert.Equal(payload.Artifact.Sha256, inventory.GetProperty("artifact").GetProperty("sha256").GetString());
        Assert.Equal(22, inventory.GetProperty("records").GetArrayLength());
        Assert.Equal(
            ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(payload.Inventory)),
            inventory.GetProperty("records_sha256").GetString()
        );
        Assert.False(File.Exists(context.OutputPath("activation_cache")));
        SnapshotJson.RequireSnapshotShape(snapshot);
        AssertFlatDigestFieldsRefused(snapshot);
    }

    /// <summary>Flat decision-digest fields in place of the version category maps are refused as unknown.</summary>
    private static void AssertFlatDigestFieldsRefused(JsonElement snapshot)
    {
        JsonObject invalid = JsonNode.Parse(snapshot.GetRawText())!.AsObject();
        foreach (string category in new[] { "spec_versions", "file_format_versions", "protocol_versions" })
        {
            Assert.True(invalid.Remove(category));
        }
        invalid["protocol_decision_sha256"] = new string('1', 64);
        invalid["graph_decision_sha256"] = new string('2', 64);
        invalid["decision_set_sha256"] = new string('3', 64);
        JsonException failure = Assert.Throws<JsonException>(() =>
            SnapshotJson.RequireSnapshotShape(JsonSerializer.SerializeToElement(invalid))
        );
        Assert.Equal("Snapshot JSON object has unknown, missing or invalid fields.", failure.Message);
    }

    /// <summary>One native retained forward with loss over the request's own parameters, input and target.</summary>
    private static (EducationalExecution Owner, EducationalExecutionForwardResult Forward) RunNativeForward(
        string requestPath,
        EngineRequest request,
        Dictionary<string, ArtifactReference> inputs,
        AdmittedConfiguration configuration
    )
    {
        Dictionary<string, TensorView> parameters = ForwardTensorInputs.ReadParameters(
            requestPath,
            inputs["parameters"],
            configuration.ModelConfiguration
        );
        TensorView input = ForwardTensorInputs.ReadBatch(
            requestPath,
            inputs["input"],
            configuration.ModelConfiguration,
            configuration.WorkloadConfiguration!
        );
        TensorView target = ForwardTensorInputs.ReadBatch(
            requestPath,
            inputs["target"],
            configuration.ModelConfiguration,
            configuration.WorkloadConfiguration!
        );
        EducationalExecution owner = EducationalExecution.CreateGraph(
            configuration.ModelConfiguration,
            request.RequestedExecution,
            parameters
        );
        EducationalExecutionForwardResult forward = owner.Forward(
            configuration.WorkloadConfiguration!,
            input,
            inputs["input"].Sha256,
            target,
            true
        );
        return (owner, forward);
    }

    internal static JsonElement UnitProducer()
    {
        // Explicit unit-only shape fixture. It is never passed to the shipped executable or retained as execution
        // evidence.
        return JsonSerializer.SerializeToElement(
            new
            {
                implementation = new
                {
                    projection_id = "csharp_dotnet",
                    family_id = "dotnet_educational",
                    engine_id = "dotnet_educational",
                    registered = true,
                },
                source = new
                {
                    commit = new string('1', 40),
                    tree = new string('2', 40),
                    roots = UnitRoots,
                },
                toolchain = new[] { new { name = "unit_fixture", version = "1" } },
                dependency_locks = new
                {
                    files = new[] { new { path = "unit-fixture.lock", sha256 = new string('3', 64) } },
                    absence_reason = (string?)null,
                },
                build_artifacts = new
                {
                    files = new[] { new { path = "unit-fixture.dll", sha256 = new string('4', 64) } },
                    absence_reason = (string?)null,
                },
            }
        );
    }
}
