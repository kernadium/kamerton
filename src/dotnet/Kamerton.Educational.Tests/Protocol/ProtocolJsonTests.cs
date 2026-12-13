using System;
using System.Collections.Generic;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Tests.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.Protocol;

/// <summary>Verifies closed protocol JSON parsing and RFC 8785 canonicalization.</summary>
public sealed partial class ProtocolJsonTests
{
    /// <summary>Verifies exact snake-case request deserialization.</summary>
    [Fact]
    public void ShouldDeserializeExactSnakeCaseRequestWhenPayloadMatchesSchema()
    {
        // Given: a UTF-8 request payload using the exact closed snake-case schema.
        byte[] bytes = Encoding.UTF8.GetBytes(RunnerTestContext.RequestJson);

        // When: the protocol request is deserialized.
        EngineRequest request = ProtocolJson.DeserializeRequest(bytes);

        // Then: the request retains its identifiers and substitution policy.
        Assert.Equal("request-1", request.RequestId);
        Assert.Equal("project_owned_scalar", request.RequestedExecution.ProviderId);
        Assert.False(request.AllowSubstitution);
    }

    /// <summary>Verifies rejection of request fields outside the closed schema.</summary>
    [Fact]
    public void ShouldRejectUnknownRequestFieldWhenSchemaIsClosed()
    {
        // Given: an otherwise valid request containing one unknown top-level field.
        byte[] bytes = Encoding.UTF8.GetBytes(
            RunnerTestContext.RequestJson.Replace(
                "\"expected_outputs\":[]",
                "\"expected_outputs\":[],\"unknown\":true",
                StringComparison.Ordinal
            )
        );

        // When: deserialization attempts to admit the expanded payload.
        void Act()
        {
            ProtocolJson.DeserializeRequest(bytes);
        }

        // Then: the closed request schema rejects the unknown field.
        Assert.Throws<ArgumentException>(Act);
    }

    /// <summary>Verifies rejection of duplicate properties at nested depths.</summary>
    [Fact]
    public void ShouldRejectDuplicatePropertyWhenPropertyAppearsAtAnyDepth()
    {
        // Given: a request containing duplicate nested target properties.
        byte[] bytes = Encoding.UTF8.GetBytes(
            RunnerTestContext.RequestJson.Replace(
                "\"target_id\":\"cpu\"",
                "\"target_id\":\"cpu\",\"target_id\":\"gpu\"",
                StringComparison.Ordinal
            )
        );

        // When: deserialization scans the duplicate property names.
        void Act()
        {
            ProtocolJson.DeserializeRequest(bytes);
        }

        // Then: strict JSON parsing rejects the duplicate property.
        Assert.Throws<JsonException>(Act);
    }

    /// <summary>Verifies rejection of a UTF-8 byte-order mark.</summary>
    [Fact]
    public void ShouldRejectUtf8ByteOrderMarkWhenPayloadBeginsWithBom()
    {
        // Given: an otherwise valid request prefixed by a UTF-8 byte-order mark.
        byte[] payload = Encoding.UTF8.GetBytes(RunnerTestContext.RequestJson);
        byte[] bytes = new byte[payload.Length + 3];
        bytes[0] = 0xEF;
        bytes[1] = 0xBB;
        bytes[2] = 0xBF;
        payload.CopyTo(bytes, 3);

        // When: deserialization reads the prefixed payload.
        void Act()
        {
            ProtocolJson.DeserializeRequest(bytes);
        }

        // Then: strict JSON parsing rejects the byte-order mark.
        Assert.Throws<JsonException>(Act);
    }

    /// <summary>Verifies closed snake-case report serialization.</summary>
    [Fact]
    public void ShouldSerializeClosedSnakeCaseReportWhenReportIsValid()
    {
        // Given: a valid capability-refusal report with noncanonical provenance key order.
        ExecutionConfiguration execution = CreateExecution();
        using JsonDocument provenanceDocument = JsonDocument.Parse("{\"z\":\"€\",\"a\":1}");
        EngineReport report = new(
            ProtocolConstants.ContractId,
            "request-1",
            new string('0', 64),
            "selftest",
            ProtocolConstants.CapabilityRefusedStatus,
            ProtocolConstants.CapabilityRefusedExitCode,
            execution,
            execution,
            [],
            [],
            new CapabilityRefusal(
                CapabilityRegistry.DotNetEducationalStrictScalarSemantics.UnsupportedReasonCode,
                "Not ready.",
                CapabilityRegistry.DotNetEducationalStrictScalarSemantics.PredicateId,
                false
            ),
            null,
            null,
            provenanceDocument.RootElement.Clone()
        );

        // When: the report is serialized to protocol JSON.
        string json = Encoding.UTF8.GetString(ProtocolJson.SerializeReport(report));

        // Then: the output is closed snake case and RFC 8785 canonical.
        Assert.StartsWith("{\"capabilities\":null,\"contract_id\":", json, StringComparison.Ordinal);
        Assert.Equal(json, Encoding.UTF8.GetString(ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(json))));
        Assert.Contains("\"provenance\":{\"a\":1,\"z\":\"€\"}", json, StringComparison.Ordinal);
        Assert.Contains("\"request_sha256\":", json, StringComparison.Ordinal);
        Assert.Contains("\"capabilities\":null", json, StringComparison.Ordinal);
        Assert.DoesNotContain("RequestSha256", json, StringComparison.Ordinal);
    }

    /// <summary>
    /// Verifies inline train losses retain exact widened FP32 bits through both serialization stages.
    /// </summary>
    [Fact]
    public void ShouldPreserveInlineLossWhenReportValueUsesFormatterBoundary()
    {
        // Given: an actual FP32-representable loss at the independently verified formatter boundary
        const ulong ExpectedBits = 0x3e60000000000000UL;
        float storedLoss = BitConverter.UInt32BitsToSingle(0x33000000U);
        ExecutionConfiguration execution = CreateExecution();
        JsonElement step = ProtocolJson.SerializeReportValue(new { loss = (double)storedLoss });
        JsonElement provenance = ProtocolJson.SerializeReportValue(new { train_steps = new[] { step } });
        EngineReport report = new(
            ProtocolConstants.ContractId,
            "request-1",
            new string('0', 64),
            "train",
            ProtocolConstants.SuccessStatus,
            ProtocolConstants.SuccessExitCode,
            execution,
            execution,
            [],
            [],
            null,
            null,
            null,
            provenance
        );

        // When: the intermediate JSON value is incorporated into the ordinary final report
        using JsonDocument document = JsonDocument.Parse(ProtocolJson.SerializeReport(report));
        JsonElement loss = document
            .RootElement.GetProperty("provenance")
            .GetProperty("train_steps")[0]
            .GetProperty("loss");

        // Then: neither stage has replaced the stored loss by its binary64 predecessor
        Assert.Equal("2.9802322387695312e-8", step.GetProperty("loss").GetRawText());
        Assert.Equal("2.9802322387695312e-8", loss.GetRawText());
        Assert.Equal(ExpectedBits, BitConverter.DoubleToUInt64Bits(loss.GetDouble()));
    }

    /// <summary>Verifies request construction snapshots caller-owned collections and JSON.</summary>
    [Fact]
    public void ShouldRetainRequestSnapshotWhenCallerMutatesConstructionValues()
    {
        // Given: a request built from caller-owned collections and temporary JSON storage.
        List<ArtifactReference> inputs = [];
        List<OutputDeclaration> outputs = [];
        EngineRequest request;
        using (JsonDocument configurationDocument = JsonDocument.Parse("{\"value\":1}"))
        {
            request = new EngineRequest(
                ProtocolConstants.ContractId,
                "request-1",
                "selftest",
                "outputs",
                CreateExecution(),
                false,
                configurationDocument.RootElement,
                inputs,
                outputs
            );
        }

        // When: the caller mutates both collections after request construction.
        inputs.Add(
            new ArtifactReference(
                "input",
                "contract",
                "application/octet-stream",
                "input.bin",
                "1",
                new string('0', 64)
            )
        );
        outputs.Add(new OutputDeclaration("output", "contract", "application/octet-stream", "output.bin"));

        // Then: the request retains empty collections and its cloned configuration.
        Assert.Empty(request.Inputs);
        Assert.Empty(request.ExpectedOutputs);
        Assert.Equal(1, request.Configuration.GetProperty("value").GetInt32());
    }

    /// <summary>Verifies report construction snapshots caller-owned collections and JSON.</summary>
    [Fact]
    public void ShouldRetainReportSnapshotWhenCallerMutatesConstructionValues()
    {
        // Given: a report built from caller-owned collections and temporary provenance JSON.
        List<ArtifactReference> inputs = [];
        List<ArtifactReference> outputs = [];
        ExecutionConfiguration execution = CreateExecution();
        EngineReport report;
        using (JsonDocument provenanceDocument = JsonDocument.Parse("{\"build\":\"one\"}"))
        {
            report = new EngineReport(
                ProtocolConstants.ContractId,
                "request-1",
                new string('0', 64),
                "selftest",
                ProtocolConstants.SuccessStatus,
                ProtocolConstants.SuccessExitCode,
                execution,
                execution,
                inputs,
                outputs,
                null,
                null,
                null,
                provenanceDocument.RootElement
            );
        }

        // When: the caller appends artifacts after report construction.
        ArtifactReference artifact = new(
            "artifact",
            "contract",
            "application/octet-stream",
            "artifact.bin",
            "1",
            new string('0', 64)
        );
        inputs.Add(artifact);
        outputs.Add(artifact);

        // Then: the report retains empty collections and its cloned provenance.
        Assert.Empty(report.Inputs);
        Assert.Empty(report.Outputs);
        Assert.Equal("one", report.Provenance.GetProperty("build").GetString());
    }

    private static ExecutionConfiguration CreateExecution()
    {
        return new ExecutionConfiguration(
            "dotnet_educational",
            "cpu_scalar",
            EducationalExecutionCatalog.ProviderId,
            EducationalExecutionCatalog.Fp32DiagnosticConfigurationId,
            "cpu",
            "host_cpu",
            "fp32",
            "fp32",
            "fp32",
            "fp32",
            "forbid"
        );
    }
}
