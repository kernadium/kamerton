using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner.Capability;

namespace Kamerton.Educational.Tests.Capability;

/// <summary>Actual educational evidence construction and deliberately corrupted test inputs.</summary>
internal static class CapabilityEvidenceVerifierFixture
{
    internal const string ProducerIdentitySha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    private static readonly string[] ProducerArguments = ["capability-probe"];

    internal static CapabilityAssessment CreateAssessment()
    {
        return CapabilityAssessment.Evaluate(
            new ValidatedExecutionConfiguration(EducationalExecutionProfile.Fp32Diagnostic)
        );
    }

    internal static ArtifactReference CreateArtifact(ReadOnlySpan<byte> evidence)
    {
        return new ArtifactReference(
            CapabilityReportBinding.EvidenceOutputName,
            ProtocolConstants.ContractId,
            CapabilityReportBinding.EvidenceMediaType,
            CapabilityQueryTestContext.EvidenceRelativePath,
            evidence.Length.ToString(CultureInfo.InvariantCulture),
            Convert.ToHexStringLower(SHA256.HashData(evidence))
        );
    }

    internal static byte[] AlterFirstTopologyFactIdentity(ReadOnlySpan<byte> original)
    {
        return MutateEvidence(original, static evidence =>
        {
            JsonArray queries = evidence["topology_queries"]!.AsArray();
            queries[0]!.AsObject()["fact_id"] = "foreign_topology_fact";
        });
    }

    internal static CapabilitiesResult ComposeResult(CapabilityAssessment assessment, ArtifactReference artifact)
    {
        return new CapabilityResultComposer(assessment, artifact, ProducerArguments, ProducerIdentitySha256).Compose(
            CapabilityResultTestData.Sha256,
            []
        );
    }

    internal static CapabilitiesResult SwapFirstPredicatePointer(CapabilitiesResult result)
    {
        CapabilityPredicateRow first = result.PredicateRows.First(row =>
            row.PredicateId.EndsWith(".type_present", StringComparison.Ordinal)
        );
        CapabilityPredicateRow other = result.PredicateRows.First(row =>
            row.PredicateId.EndsWith(".type_present", StringComparison.Ordinal) && !ReferenceEquals(row, first)
        );
        CapabilityEvidenceReference source = first.EvidenceReference!;
        CapabilityEvidenceReference swapped = CapabilityEvidenceReference.RuntimeQuery(
            source.EvidencePath,
            source.EvidenceMediaType,
            source.EvidenceByteCount,
            source.EvidenceSha256,
            other.EvidenceReference!.EvidenceJsonPointer,
            source.ProducerArgv,
            source.ProducerIdentitySha256,
            source.QueryId!,
            source.ExecutedDeviceIdentity!
        );
        List<CapabilityPredicateRow> rows = [.. result.PredicateRows];
        CapabilityDeviceKey key = new(
            first.EngineId,
            first.BackendId,
            first.ProviderId,
            first.DeviceId,
            first.TargetIdentity
        );
        rows[rows.IndexOf(first)] = new CapabilityPredicateRow(key, first.PredicateId, first.PredicateValue, swapped);
        return new CapabilitiesResult(
            result.DtypeDenominatorId,
            result.DeviceRows,
            rows,
            result.SelftestFixtureRosterSha256,
            result.TrainingStateResidency
        );
    }

    internal static byte[] MutateEvidence(ReadOnlySpan<byte> original, Action<JsonObject> mutation)
    {
        JsonObject evidence = JsonNode.Parse(original)!.AsObject();
        mutation(evidence);
        return ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(evidence));
    }
}
