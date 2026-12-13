using System;
using System.Buffers;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;
using Kamerton.Optimized.Engine;

namespace Kamerton.Optimized.Runner.Capability;

/// <summary>Writes retained evidence for dotnet_optimized's observed SIMD route.</summary>
internal static class OptimizedCapabilityEvidenceJson
{
    internal static byte[] Serialize(
        OptimizedCapabilityAssessment assessment,
        string producerIdentitySha256,
        IReadOnlyList<TrainingStateResidencyRow>? residentForwardSequence = null
    )
    {
        ArgumentNullException.ThrowIfNull(assessment);
        ArgumentException.ThrowIfNullOrWhiteSpace(producerIdentitySha256);
        ArrayBufferWriter<byte> buffer = new();
        using (Utf8JsonWriter writer = new(buffer))
        {
            writer.WriteStartObject();
            CapabilityEvidenceDtoJson.WriteDeviceKey(writer, assessment.DeviceKey);
            CapabilityEvidenceDtoJson.WriteDtypePredicates(writer, assessment.DtypeRows);
            writer.WriteString("producer_identity_sha256", producerIdentitySha256);
            if (residentForwardSequence is not null)
            {
                writer.WritePropertyName("resident_forward_sequence");
                JsonSerializer.Serialize(writer, residentForwardSequence);
            }
            WriteProviderPredicates(writer, assessment);
            writer.WriteString("schema", "kamerton.dotnet_capability_evidence/v1");
            WriteScalarWitnesses(writer, assessment.ScalarAssessment);
            WriteTopologyQueries(writer);
            WriteVectorRoute(writer, assessment);
            writer.WriteEndObject();
        }

        return ProtocolJson.Canonicalize(buffer.WrittenSpan);
    }

    private static void WriteScalarWitnesses(Utf8JsonWriter writer, OptimizedStrictScalarAssessment assessment)
    {
        writer.WritePropertyName("strict_scalar");
        writer.WriteStartObject();
        writer.WriteString("battery_revision", OptimizedStrictScalarAssessment.BatteryRevision);
        writer.WriteString("executed_runtime_identity", assessment.RuntimeIdentity);
        writer.WriteString("fixture_sha256", StrictMathKatFixture.Identity.Sha256);
        writer.WritePropertyName("observed_bits");
        writer.WriteStartArray();
        foreach (ulong bits in assessment.ObservedBits)
        {
            writer.WriteStringValue(bits.ToString("x16", CultureInfo.InvariantCulture));
        }

        writer.WriteEndArray();
        writer.WriteEndObject();
    }

    private static void WriteProviderPredicates(Utf8JsonWriter writer, OptimizedCapabilityAssessment assessment)
    {
        writer.WritePropertyName("provider_predicates");
        writer.WriteStartArray();
        foreach (CapabilityPredicateRegistration registration in CapabilityRegistry.PredicateRegistrations)
        {
            if (
                registration.Dtype is not null
                || !string.Equals(
                    registration.ProviderRouteId,
                    CapabilityRegistry.DotNetOptimizedVectorInstructionRoutePresent.ProviderRouteId,
                    StringComparison.Ordinal
                )
            )
            {
                continue;
            }

            CapabilityEvidenceDtoJson.WriteProviderPredicate(
                writer,
                registration.PredicateId,
                assessment.PredicateValue(registration).RequireBoolean()
            );
        }

        writer.WriteEndArray();
    }

    private static void WriteTopologyQueries(Utf8JsonWriter writer)
    {
        CapabilityEvidenceDtoJson.WriteNotExposedTopologyQueries(
            writer,
            OptimizedCapabilityAssessment.NotExposedTopologyFactIds,
            OptimizedCapabilityAssessment.NotExposedReasonCode
        );
    }

    private static void WriteVectorRoute(Utf8JsonWriter writer, OptimizedCapabilityAssessment assessment)
    {
        writer.WritePropertyName("vector_route");
        writer.WriteStartObject();
        if (assessment.VectorInstructionRoutePresent)
        {
            writer.WriteString("executed_operation_id", OptimizedCapabilityAssessment.VectorProbeOperationId);
            writer.WriteString(
                "executed_vector_chunk_count",
                assessment.ExecutedVectorChunkCount!.Value.ToString(CultureInfo.InvariantCulture)
            );
            writer.WriteString("instruction_mechanism", assessment.InstructionMechanism);
            writer.WriteString("lane_count", assessment.VectorLaneCount!.Value.ToString(CultureInfo.InvariantCulture));
        }

        writer.WriteBoolean("present", assessment.VectorInstructionRoutePresent);
        writer.WriteEndObject();
    }
}
