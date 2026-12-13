using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Runner.Gradient;
using Kamerton.RunnerSupport.RequestContracts;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.Optimized.Tests;

/// <summary>
/// Pins the shared Kamerton.RunnerSupport refusal behavior adopted by dotnet_optimized for reset
/// selection, non-train-step gradient provenance, and dump-activations request envelopes.
/// </summary>
public sealed class RunnerSharedContractTests
{
    private const string EmptySha256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

    /// <summary>Pins the shared ResetSelection refusal messages for every semantic defect class.</summary>
    /// <param name="selectionJson">Canonical selection JSON containing one semantic defect.</param>
    /// <param name="expectedMessage">The exact shared refusal message.</param>
    [Theory]
    [InlineData("{\"selected_coordinates\":[]}", "Reset requires at least one selected coordinate.", Label = "empty")]
    [InlineData(
        "{\"selected_coordinates\":[{\"block_number\":\"0\",\"intermediate_index\":\"1\"},"
            + "{\"block_number\":\"0\",\"intermediate_index\":\"1\"}]}",
        "Reset coordinates must be in range, unique and numerically ascending.",
        Label = "duplicate"
    )]
    [InlineData(
        "{\"selected_coordinates\":[{\"block_number\":\"0\",\"intermediate_index\":\"1\"},"
            + "{\"block_number\":\"0\",\"intermediate_index\":\"0\"}]}",
        "Reset coordinates must be in range, unique and numerically ascending.",
        Label = "descending"
    )]
    [InlineData(
        "{\"selected_coordinates\":[{\"block_number\":\"2\",\"intermediate_index\":\"0\"}]}",
        "Reset coordinates must be in range, unique and numerically ascending.",
        Label = "out-of-range"
    )]
    [InlineData(
        "{\"selected_coordinates\":[{\"block_number\":0,\"intermediate_index\":\"0\"}]}",
        "Reset coordinates must use unsigned decimal strings.",
        Label = "numeric-coordinate"
    )]
    [InlineData(
        "{\"selected_coordinates\":[{\"block_number\":\"00\",\"intermediate_index\":\"0\"}]}",
        "Reset coordinate is outside its canonical dimension domain.",
        Label = "leading-zero"
    )]
    [InlineData(
        "{\"selected_coordinates\":[{\"block_number\":\"0\"}]}",
        "Reset selection has invalid declared fields or values.",
        Label = "missing-coordinate-field"
    )]
    public void ShouldPublishSharedResetSelectionMessageWhenAuthenticatedSelectionIsInvalid(
        string selectionJson,
        string expectedMessage
    )
    {
        // Given: An authenticated reset-selection leaf containing one semantic defect.
        string directory = TestDirectories.Create("kamerton-shared-reset-selection");
        try
        {
            byte[] payload = Encoding.UTF8.GetBytes(selectionJson);
            string requestPath = Path.Combine(directory, "request.json");
            File.WriteAllBytes(Path.Combine(directory, "reset_selection.json"), payload);
            ArtifactReference artifact = new(
                "reset_selection",
                ProtocolConstants.ContractId,
                "application/json",
                "reset_selection.json",
                payload.LongLength.ToString(CultureInfo.InvariantCulture),
                Convert.ToHexStringLower(SHA256.HashData(payload))
            );
            ModelConfiguration model = new(2, 2, 3, 1, 2, true, 1.0E-6);

            // When: Shared ResetSelection decodes and validates the authenticated leaf.
            ArgumentException failure = Assert.Throws<ArgumentException>(() =>
                ResetSelection.Read(requestPath, artifact, model)
            );

            // Then: The exact adopted shared refusal message is preserved.
            Assert.Equal(expectedMessage, failure.Message);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>
    /// Pins that non-train-step gradient producer reports must carry null selftest provenance.
    /// </summary>
    /// <param name="verb">A non-train-step gradient-producing verb.</param>
    [Theory]
    [InlineData("backward", Label = "backward-nonnull-selftest")]
    [InlineData("backward-from-cache", Label = "backward-from-cache-nonnull-selftest")]
    public void ShouldRejectNonTrainStepGradientProducerWhenSelftestProvenanceIsNonNull(string verb)
    {
        // Given: An otherwise closed successful backward producer report whose provenance.selftest is non-null.
        string directory = TestDirectories.Create("kamerton-shared-gradient-provenance");
        try
        {
            JsonObject reportNode = BuildMinimalGradientProducerReport(verb);
            reportNode["provenance"]!["selftest"] = new JsonObject();
            byte[] payload = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(reportNode.ToJsonString()));
            string requestPath = Path.Combine(directory, "request.json");
            File.WriteAllBytes(Path.Combine(directory, "gradient_report.json"), payload);
            ArtifactReference artifact = new(
                "gradient_snapshot_report",
                ProtocolConstants.ContractId,
                "application/json",
                "gradient_report.json",
                payload.LongLength.ToString(CultureInfo.InvariantCulture),
                Convert.ToHexStringLower(SHA256.HashData(payload))
            );

            // When: OptimizedGradientProducerReport authenticates the report through SnapshotProducerReport.
            JsonException failure = Assert.Throws<JsonException>(() =>
                OptimizedGradientProducerReport.Read(requestPath, artifact)
            );

            // Then: Non-null graph selftest provenance is rejected by the shared shape guard.
            Assert.Equal("Snapshot member has an invalid JSON type.", failure.Message);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Pins the shared dump-activations refusal messages across all envelope defect classes.</summary>
    /// <param name="defect">The single envelope defect injected into an otherwise valid request.</param>
    /// <param name="expectedMessage">The exact shared refusal message.</param>
    [Theory]
    [InlineData(
        "nonnull-workload",
        "dump-activations requires a null workload, cache and original forward report inputs, and one cache output.",
        Label = "nonnull-workload"
    )]
    [InlineData(
        "extra-input",
        "dump-activations requires a null workload, cache and original forward report inputs, and one cache output.",
        Label = "extra-input"
    )]
    [InlineData(
        "duplicate-cache",
        "dump-activations has an unknown or duplicate input role.",
        Label = "duplicate-cache-input"
    )]
    [InlineData(
        "unknown-input",
        "dump-activations has an unknown or duplicate input role.",
        Label = "unknown-input-role"
    )]
    [InlineData(
        "wrong-output-role",
        "dump-activations requires one activation_cache output.",
        Label = "wrong-output-role"
    )]
    [InlineData(
        "wrong-output-media",
        "forward artifacts require the exact TensorPack contract and media type.",
        Label = "wrong-output-media-type"
    )]
    [InlineData(
        "wrong-report-media",
        "dump-activations activation_cache_report requires engine-protocol JSON.",
        Label = "wrong-report-media-type"
    )]
    [InlineData(
        "wrong-report-contract",
        "dump-activations activation_cache_report requires engine-protocol JSON.",
        Label = "wrong-report-contract-id"
    )]
    public void ShouldPublishSharedDumpActivationsMessageWhenRequestEnvelopeIsInvalid(
        string defect,
        string expectedMessage
    )
    {
        // Given: A valid dump-activations request envelope mutated by exactly one defect.
        (EngineRequest request, WorkloadConfiguration? workload) = BuildDumpActivationsEnvelope(defect);

        // When: The shared DumpActivationsRequestContract validates the envelope.
        ArgumentException failure = Assert.Throws<ArgumentException>(() =>
            DumpActivationsRequestContract.RequireEnvelope(request, workload)
        );

        // Then: The exact unified refusal message is returned.
        Assert.Equal(expectedMessage, failure.Message);
    }

    private static (EngineRequest Request, WorkloadConfiguration? Workload) BuildDumpActivationsEnvelope(string defect)
    {
        ArtifactReference cacheInput = new(
            "activation_cache",
            ForwardRequestContract.TensorPackContract,
            ForwardRequestContract.TensorPackMediaType,
            "cache.tpk",
            "1",
            EmptySha256
        );
        ArtifactReference reportInput = new(
            "activation_cache_report",
            ProtocolConstants.ContractId,
            "application/json",
            "report.json",
            "1",
            EmptySha256
        );
        OutputDeclaration cacheOutput = new(
            "activation_cache",
            ForwardRequestContract.TensorPackContract,
            ForwardRequestContract.TensorPackMediaType,
            "outputs/cache.tpk"
        );
        List<ArtifactReference> inputs = [cacheInput, reportInput];
        List<OutputDeclaration> outputs = [cacheOutput];
        WorkloadConfiguration? workload = null;
        if (defect == "nonnull-workload")
        {
            workload = new WorkloadConfiguration(1, null);
        }
        else if (defect == "extra-input")
        {
            inputs.Add(cacheInput with { Name = "extra_input" });
        }
        else if (defect == "duplicate-cache")
        {
            inputs = [cacheInput, cacheInput];
        }
        else if (defect == "unknown-input")
        {
            inputs = [cacheInput, reportInput with { Name = "foreign_role" }];
        }
        else if (defect == "wrong-output-role")
        {
            outputs = [cacheOutput with { Name = "output" }];
        }
        else if (defect == "wrong-output-media")
        {
            outputs = [cacheOutput with { MediaType = "application/octet-stream" }];
        }
        else if (defect == "wrong-report-media")
        {
            inputs = [cacheInput, reportInput with { MediaType = "application/octet-stream" }];
        }
        else if (defect == "wrong-report-contract")
        {
            inputs = [cacheInput, reportInput with { ContractId = ForwardRequestContract.TensorPackContract }];
        }

        EngineRequest baseline = ProtocolJson.DeserializeRequest(
            Encoding.UTF8.GetBytes(OptimizedRunnerTestContext.RequestJson)
        );
        EngineRequest request = new(
            baseline.ContractId,
            baseline.RequestId,
            "dump-activations",
            baseline.OutputDirectory,
            baseline.RequestedExecution,
            baseline.AllowSubstitution,
            baseline.Configuration,
            inputs,
            outputs
        );
        return (request, workload);
    }

    private static JsonObject BuildMinimalGradientProducerReport(string verb)
    {
        EngineRequest baseline = ProtocolJson.DeserializeRequest(
            Encoding.UTF8.GetBytes(OptimizedRunnerTestContext.RequestJson)
        );
        JsonNode execution = JsonSerializer.SerializeToNode(baseline.RequestedExecution)!;
        return new JsonObject
        {
            ["contract_id"] = ProtocolConstants.ContractId,
            ["request_id"] = "request-1",
            ["request_sha256"] = EmptySha256,
            ["verb"] = verb,
            ["status"] = ProtocolConstants.SuccessStatus,
            ["exit_code"] = ProtocolConstants.SuccessExitCode,
            ["requested_execution"] = execution.DeepClone(),
            ["resolved_execution"] = execution.DeepClone(),
            ["inputs"] = new JsonArray(),
            ["outputs"] = new JsonArray(),
            ["refusal"] = null,
            ["error"] = null,
            ["capabilities"] = null,
            ["provenance"] = new JsonObject
            {
                ["selftest"] = null,
                ["snapshots"] = new JsonArray(),
                ["source_state_configuration_sha256"] = null,
                ["train_steps"] = new JsonArray(),
                ["update_evidence"] = null,
            },
        };
    }
}
