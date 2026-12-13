using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;
using Kamerton.Optimized.Engine;

namespace Kamerton.Optimized.Runner.Capability;

/// <summary>Reverifies dotnet_optimized's retained evidence and every embedded reference.</summary>
internal static class OptimizedCapabilityEvidenceVerifier
{
    internal static void Verify(
        ReadOnlySpan<byte> evidenceBytes,
        ArtifactReference artifact,
        CapabilitiesResult result,
        OptimizedCapabilityAssessment assessment,
        IReadOnlyList<string> producerArgv,
        string producerIdentitySha256
    )
    {
        ArgumentNullException.ThrowIfNull(artifact);
        ArgumentNullException.ThrowIfNull(result);
        ArgumentNullException.ThrowIfNull(assessment);
        ArgumentNullException.ThrowIfNull(producerArgv);
        using JsonDocument document = CapabilityEvidenceEnvelope.ParseCanonical(evidenceBytes, artifact);
        CapabilityEvidenceEnvelope.Require(
            result.DeviceRows.Count == 1,
            "The SIMD route must report exactly one device."
        );
        JsonElement evidence = document.RootElement;
        if (result.ResidentForwardSequence is not null)
        {
            Require(
                ProtocolJson
                    .Canonicalize(
                        System.Text.Encoding.UTF8.GetBytes(
                            evidence.GetProperty("resident_forward_sequence").GetRawText()
                        )
                    )
                    .AsSpan()
                    .SequenceEqual(
                        ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(result.ResidentForwardSequence))
                    ),
                "Resident forward advertisement differs from its executed probe."
            );
        }
        RequireField(evidence, "schema", "kamerton.dotnet_capability_evidence/v1");
        Require(
            evidence.GetProperty("dtype_predicates").GetArrayLength() == 2
                && evidence.GetProperty("provider_predicates").GetArrayLength() == 3
                && evidence.GetProperty("topology_queries").GetArrayLength() == 7,
            "Capability evidence denominator is incomplete."
        );
        CapabilityDeviceRow device = result.DeviceRows[0];
        VerifyScalarWitnesses(evidence.GetProperty("strict_scalar"), assessment.ScalarAssessment);
        VerifyDeviceKey(evidence.GetProperty("device_key"), device, assessment.DeviceKey);
        RequireField(evidence, "producer_identity_sha256", producerIdentitySha256);
        VerifyPredicates(evidence, artifact, result, assessment, producerArgv, producerIdentitySha256);
        OptimizedCapabilityTopologyVerifier.Verify(
            evidence,
            artifact,
            device,
            assessment,
            producerArgv,
            producerIdentitySha256
        );
    }

    private static void VerifyScalarWitnesses(JsonElement evidence, OptimizedStrictScalarAssessment assessment)
    {
        RequireField(evidence, "battery_revision", OptimizedStrictScalarAssessment.BatteryRevision);
        RequireField(evidence, "executed_runtime_identity", assessment.RuntimeIdentity);
        RequireField(evidence, "fixture_sha256", StrictMathKatFixture.Identity.Sha256);
        JsonElement bits = evidence.GetProperty("observed_bits");
        Require(
            bits.GetArrayLength() == OptimizedStrictScalarAssessment.WitnessCount,
            "Scalar capability evidence must retain every executed witness."
        );
        for (int index = 0; index < assessment.ObservedBits.Length; index++)
        {
            Require(
                bits[index].GetString() == assessment.ObservedBits[index].ToString("x16", CultureInfo.InvariantCulture),
                "Scalar capability evidence differs from its executed observation."
            );
        }
    }

    private static void VerifyPredicates(
        JsonElement evidence,
        ArtifactReference artifact,
        CapabilitiesResult result,
        OptimizedCapabilityAssessment assessment,
        IReadOnlyList<string> producerArgv,
        string producerIdentitySha256
    )
    {
        foreach (CapabilityPredicateRow predicate in result.PredicateRows)
        {
            CapabilityPredicateRegistration registration = OptimizedCapabilityEvidenceAddressing.Registration(
                predicate.PredicateId
            );
            Require(
                string.Equals(
                    registration.ProviderRouteId,
                    CapabilityRegistry.DotNetOptimizedVectorInstructionRoutePresent.ProviderRouteId,
                    StringComparison.Ordinal
                ),
                "Capability result contains a predicate from another provider route."
            );
            Require(
                predicate.PredicateValue == assessment.PredicateValue(registration),
                "Capability predicate differs from the observed engine fact."
            );
            if (predicate.PredicateValue.IsNotClaimed)
            {
                JsonElement unclaimed = CapabilityJsonPointer.Resolve(
                    evidence,
                    OptimizedCapabilityEvidenceAddressing.ExpectedPointer(registration)
                );
                Require(
                    registration.Dtype is not null
                        && predicate.EvidenceReference is null
                        && !string.IsNullOrWhiteSpace(predicate.MissingProof)
                        && unclaimed.ValueKind == JsonValueKind.String
                        && unclaimed.GetString() == "not_claimed",
                    "Unclaimed optimized capability does not join its missing proof and retained answer."
                );
                continue;
            }

            CapabilityEvidenceReference reference = predicate.EvidenceReference
                ?? throw new InvalidOperationException("The observed .NET predicate must retain its actual proof.");
            OptimizedCapabilityEvidenceAddressing.VerifyReference(
                reference,
                artifact,
                producerArgv,
                producerIdentitySha256
            );
            OptimizedCapabilityEvidenceAddressing.VerifyPredicateProvenance(
                reference,
                registration,
                predicate,
                assessment
            );
            string expectedPointer = OptimizedCapabilityEvidenceAddressing.ExpectedPointer(registration);
            Require(
                string.Equals(reference.EvidenceJsonPointer, expectedPointer, StringComparison.Ordinal),
                "Capability predicate evidence pointer does not bind its registered fact."
            );
            OptimizedCapabilityEvidenceAddressing.VerifyContainingRowIdentity(evidence, registration);
            JsonElement resolved = CapabilityJsonPointer.Resolve(evidence, expectedPointer);
            Require(
                resolved.ValueKind is JsonValueKind.True or JsonValueKind.False
                    && resolved.GetBoolean() == predicate.PredicateValue,
                "Capability predicate evidence value does not match its result row."
            );
        }
    }

    internal static void VerifyDeviceKey(
        JsonElement evidence,
        CapabilityDeviceRow device,
        CapabilityDeviceKey assessmentKey
    )
    {
        CapabilityDeviceKey resultKey = new(
            device.EngineId,
            device.BackendId,
            device.ProviderId,
            device.DeviceId,
            device.TargetIdentity
        );
        Require(resultKey == assessmentKey, "Device identity changed after capability assessment.");
        CapabilityEvidenceEnvelope.VerifyDeviceKeyFields(evidence, device);
    }

    private static void RequireField(JsonElement owner, string name, string expected)
    {
        CapabilityEvidenceDtoAddressing.RequireField(owner, name, expected);
    }

    private static void Require(bool condition, string message)
    {
        CapabilityEvidenceEnvelope.Require(condition, message);
    }
}
