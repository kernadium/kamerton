using System;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;
using Kamerton.Educational.Runner.Capability;
using Kamerton.Educational.Tests.Selftest;
using Kamerton.Educational.Tests.TrainingState;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.Capability;

/// <summary>Verifies the complete retained capability-query vertical.</summary>
public sealed class CapabilityQueryTests
{
    /// <summary>Verifies one valid request publishes authenticated evidence and result rows.</summary>
    [Fact]
    public void ShouldPublishCompleteEvidenceWhenCapabilitiesRequestIsValid()
    {
        // Given: A closed request and authenticated synthetic roster, not shipped fixture evidence
        DeclaredSelftestRoster roster = DeclaredSelftestRosterTests.CreateAuthenticatedControl();
        using CapabilityQueryRun run = CapabilityQueryTestContext.RunPrepared(roster);

        // When: The success report and retained evidence are independently parsed
        byte[] evidenceBytes = run.ReadEvidence();
        using JsonDocument evidenceDocument = JsonDocument.Parse(evidenceBytes);
        using JsonDocument reportDocument = run.ReadReport();

        // Then: The transaction authenticates the complete denominator and every evidence join
        Assert.Equal(ProtocolConstants.SuccessExitCode, run.ExitCode);
        Assert.Equal(evidenceBytes, ProtocolJson.Canonicalize(evidenceBytes));
        VerifyReportEnvelope(reportDocument.RootElement, evidenceBytes);
        string producerIdentity = Convert.ToHexStringLower(
            SHA256.HashData(File.ReadAllBytes(typeof(CapabilityAssessment).Assembly.Location))
        );
        VerifyEvidenceDocument(evidenceDocument.RootElement, producerIdentity);
        VerifyCapabilityRows(reportDocument.RootElement, evidenceDocument.RootElement);
        JsonElement capabilities = reportDocument.RootElement.GetProperty("capabilities");
        Assert.Equal(7, capabilities.EnumerateObject().Count());
        Assert.Equal(roster.Sha256, capabilities.GetProperty("selftest_fixture_roster_sha256").GetString());
        Assert.Equal(
            roster.AdmittedRoutes,
            WhenTrainingStateResidencyIsRead
                .Read(
                    JsonSerializer.SerializeToUtf8Bytes(capabilities.GetProperty("training_state_residency")),
                    roster.AdmittedRoutes
                )
                .Select(row => row.ResolvedExecution)
        );
        Assert.All(capabilities.GetProperty("training_state_residency").EnumerateArray(), row =>
            Assert.Equal("implemented", row.GetProperty("status").GetString())
        );
    }

    /// <summary>Verifies every capabilities-only request constraint is enforced.</summary>
    /// <param name="existing">The exact valid request fragment to replace.</param>
    /// <param name="replacement">The invalid request fragment.</param>
    [Theory]
    [InlineData("\"configuration\":{}", "\"configuration\":{\"unknown\":true}", Label = "configuration-not-empty")]
    [InlineData(
        "\"inputs\":[]",
        "\"inputs\":[{\"name\":\"input\",\"contract_id\":\"kamerton:test_input:1.0\","
            + "\"media_type\":\"application/octet-stream\",\"path\":\"input.bin\","
            + "\"byte_count\":\"1\",\"sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\"}]",
        Label = "inputs-not-empty"
    )]
    [InlineData("\"allow_substitution\":false", "\"allow_substitution\":true", Label = "substitution-enabled")]
    [InlineData(
        "\"expected_outputs\":[{\"name\":\"capability_evidence\",\"contract_id\":\"kamerton:engine_protocol:1.0\",\"media_type\":\"application/json\",\"path\":\"outputs/capability.json\"}]",
        "\"expected_outputs\":[]",
        Label = "output-missing"
    )]
    [InlineData("\"name\":\"capability_evidence\"", "\"name\":\"other_evidence\"", Label = "output-name")]
    [InlineData(
        "\"contract_id\":\"kamerton:engine_protocol:1.0\",\"media_type\":\"application/json\",\"path\":\"outputs/capability.json\"",
        "\"contract_id\":\"kamerton:test_output:1.0\",\"media_type\":\"application/json\",\"path\":\"outputs/capability.json\"",
        Label = "output-contract"
    )]
    [InlineData(
        "\"media_type\":\"application/json\",\"path\":\"outputs/capability.json\"",
        "\"media_type\":\"application/octet-stream\",\"path\":\"outputs/capability.json\"",
        Label = "output-media-type"
    )]
    public void ShouldRejectRequestWhenCapabilitiesShapeIsInvalid(string existing, string replacement)
    {
        // Given: A capabilities request with one invalid verb-specific field
        string invalid = CapabilityQueryTestContext.RequestJson.Replace(
            existing,
            replacement,
            StringComparison.Ordinal
        );

        // When: The runner validates the capabilities request before assessment
        using CapabilityQueryRun run = CapabilityQueryTestContext.Run(invalid);

        // Then: The malformed operation shape is a usage error with no evidence artifact
        Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorExitCode, run.ExitCode);
        using JsonDocument report = run.ReadReport();
        CapabilityReportAssertions.RequireCurrentProvenance(report.RootElement);
        Assert.False(File.Exists(run.EvidencePath));
    }

    private static void VerifyReportEnvelope(JsonElement report, byte[] evidenceBytes)
    {
        Assert.Equal(ProtocolConstants.SuccessExitCode, report.GetProperty("exit_code").GetInt32());
        JsonElement output = CapabilityReportAssertions.AssertSingleSuccessOutputIdentity(report, evidenceBytes);
        Assert.Equal("capability_evidence", output.GetProperty("name").GetString());
        Assert.Equal(ProtocolConstants.ContractId, output.GetProperty("contract_id").GetString());
        Assert.Equal("application/json", output.GetProperty("media_type").GetString());
    }

    private static void VerifyEvidenceDocument(JsonElement evidence, string producerIdentity)
    {
        Assert.Equal("kamerton.dotnet_capability_evidence/v1", evidence.GetProperty("schema").GetString());
        Assert.Equal(
            RuntimeInformation.RuntimeIdentifier,
            evidence.GetProperty("device_key").GetProperty("target_identity").GetProperty("value").GetString()
        );
        Assert.Equal(producerIdentity, evidence.GetProperty("producer_identity_sha256").GetString());
        Assert.Equal(25, evidence.GetProperty("witness_results").GetArrayLength());
        bool allWitnessesPassed = evidence
            .GetProperty("witness_results")
            .EnumerateArray()
            .All(static row => row.GetProperty("passed").GetBoolean());
        Assert.Equal(evidence.GetProperty("predicate_value").GetBoolean(), allWitnessesPassed);
        Assert.Equal(2, evidence.GetProperty("dtype_predicates").GetArrayLength());
        JsonElement providerPredicates = evidence.GetProperty("provider_predicates");
        Assert.Equal(
            [
                CapabilityRegistry.DotNetEducationalSoftwareManagedSharedMemoryRoutePresent.PredicateId,
                CapabilityRegistry.DotNetEducationalVectorInstructionRoutePresent.PredicateId,
            ],
            providerPredicates.EnumerateArray().Select(row => row.GetProperty("predicate_id").GetString())
        );
        Assert.All(providerPredicates.EnumerateArray(), row =>
            Assert.False(row.GetProperty("predicate_value").GetBoolean())
        );
        Assert.Equal(7, evidence.GetProperty("topology_queries").GetArrayLength());
        foreach (JsonElement query in evidence.GetProperty("topology_queries").EnumerateArray())
        {
            Assert.Equal("not_exposed", query.GetProperty("query_result").GetString());
            Assert.Equal(CapabilityAssessment.NotExposedReasonCode, query.GetProperty("reason_code").GetString());
        }
    }

    private static void VerifyCapabilityRows(JsonElement report, JsonElement evidence)
    {
        JsonElement capabilities = report.GetProperty("capabilities");
        Assert.Equal(ProtocolConstants.ContractId, capabilities.GetProperty("dtype_denominator_id").GetString());
        JsonElement device = Assert.Single(capabilities.GetProperty("device_rows").EnumerateArray());
        CapabilityQueryTestContext.VerifyDeviceKey(device, evidence.GetProperty("device_key"));
        VerifyDtypeRows(device.GetProperty("dtype_capabilities"));
        Assert.Empty(device.GetProperty("instruction_routes").EnumerateArray());
        JsonElement output = report.GetProperty("outputs")[0];
        string producerIdentity = evidence.GetProperty("producer_identity_sha256").GetString()!;
        VerifyTopology(device.GetProperty("topology"), evidence, output, producerIdentity);

        JsonElement.ArrayEnumerator predicates = capabilities.GetProperty("predicate_rows").EnumerateArray();
        Assert.Equal(9, predicates.Count());
        foreach (JsonElement predicate in capabilities.GetProperty("predicate_rows").EnumerateArray())
        {
            Assert.StartsWith(
                "dotnet_educational.cpu_scalar.project_owned_scalar.",
                predicate.GetProperty("predicate_id").GetString(),
                StringComparison.Ordinal
            );
            CapabilityQueryTestContext.VerifyDeviceKey(predicate, evidence.GetProperty("device_key"));
            JsonElement reference = predicate.GetProperty("evidence_reference");
            if (predicate.GetProperty("predicate_value").ValueKind == JsonValueKind.String)
            {
                Assert.Equal("not_claimed", predicate.GetProperty("predicate_value").GetString());
                Assert.Equal(JsonValueKind.Null, reference.ValueKind);
                Assert.False(string.IsNullOrWhiteSpace(predicate.GetProperty("missing_proof").GetString()));
                continue;
            }
            VerifyEvidenceReference(reference, output, producerIdentity);
            JsonElement resolved = CapabilityJsonPointer.Resolve(
                evidence,
                reference.GetProperty("evidence_json_pointer").GetString()!
            );
            Assert.Equal(predicate.GetProperty("predicate_value").GetBoolean(), resolved.GetBoolean());
            if (
                string.Equals(
                    predicate.GetProperty("predicate_id").GetString(),
                    evidence.GetProperty("predicate_id").GetString(),
                    StringComparison.Ordinal
                )
            )
            {
                Assert.Equal(
                    evidence.GetProperty("assessment_identity").GetString(),
                    reference.GetProperty("query_id").GetString()
                );
            }
        }
    }

    private static void VerifyDtypeRows(JsonElement rows)
    {
        string[] expectedDtypes = ["bf16", "fp32"];
        Assert.Equal(expectedDtypes.Length, rows.GetArrayLength());
        for (int index = 0; index < expectedDtypes.Length; index++)
        {
            JsonElement row = rows[index];
            Assert.Equal(expectedDtypes[index], row.GetProperty("dtype").GetString());
            Assert.True(row.GetProperty("type_present").GetBoolean());
            Assert.Equal("not_claimed", row.GetProperty("library_accelerated").GetString());
            Assert.Equal("not_claimed", row.GetProperty("native_matrix_core_on_this_device").GetString());
        }
    }

    private static void VerifyTopology(
        JsonElement topology,
        JsonElement evidence,
        JsonElement output,
        string producerIdentity
    )
    {
        VerifyNotExposed(topology.GetProperty("compute_unit_count"), evidence, output, producerIdentity);
        Assert.Equal("not_applicable", topology.GetProperty("wave_width").GetProperty("slot_state").GetString());
        JsonElement caches = topology.GetProperty("cache_hierarchy");
        foreach (string level in new[] { "l1", "l2", "llc" })
        {
            VerifyNotExposed(caches.GetProperty(level).GetProperty("capacity"), evidence, output, producerIdentity);
            VerifyNotExposed(caches.GetProperty(level).GetProperty("line_size"), evidence, output, producerIdentity);
        }

        Assert.Equal(
            "not_applicable",
            topology.GetProperty("shared_memory_size").GetProperty("slot_state").GetString()
        );
    }

    private static void VerifyNotExposed(
        JsonElement slot,
        JsonElement evidence,
        JsonElement output,
        string producerIdentity
    )
    {
        Assert.Equal("not_exposed", slot.GetProperty("slot_state").GetString());
        JsonElement reference = slot.GetProperty("non_exposure_evidence");
        VerifyEvidenceReference(reference, output, producerIdentity);
        JsonElement resolved = CapabilityJsonPointer.Resolve(
            evidence,
            reference.GetProperty("evidence_json_pointer").GetString()!
        );
        Assert.Equal("not_exposed", resolved.GetString());
    }

    private static void VerifyEvidenceReference(JsonElement reference, JsonElement output, string producerIdentity)
    {
        Assert.Equal(output.GetProperty("path").GetString(), reference.GetProperty("evidence_path").GetString());
        Assert.Equal(
            output.GetProperty("media_type").GetString(),
            reference.GetProperty("evidence_media_type").GetString()
        );
        Assert.Equal(
            output.GetProperty("byte_count").GetString(),
            reference.GetProperty("evidence_byte_count").GetString()
        );
        Assert.Equal(output.GetProperty("sha256").GetString(), reference.GetProperty("evidence_sha256").GetString());
        Assert.Equal(producerIdentity, reference.GetProperty("producer_identity_sha256").GetString());
        Assert.Equal(0, reference.GetProperty("producer_exit_code").GetInt32());
        Assert.Equal(6, reference.GetProperty("producer_argv").GetArrayLength());
    }
}
