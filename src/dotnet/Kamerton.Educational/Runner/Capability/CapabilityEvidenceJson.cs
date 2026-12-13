using System;
using System.Buffers;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;
using Kamerton.Educational.Engine.ScalarSemantics;

namespace Kamerton.Educational.Runner.Capability;

/// <summary>Writes the retained, self-contained scalar-route capability evidence artifact.</summary>
internal static class CapabilityEvidenceJson
{
    private static readonly string[] WitnessNames =
    [
        "binary64_operation_store",
        "binary32_operation_store",
        "plain_multiply_add_binary64",
        "explicit_fused_multiply_add_binary64",
        "plain_square_sum_binary32",
        "explicit_fused_square_sum_binary32",
        "round_to_nearest_even_lower",
        "round_to_nearest_even_upper",
        "divide_one_third",
        "divide_minimum_subnormal_tie_to_zero",
        "divide_minimum_subnormal_tie_to_even",
        "square_root_minimum_subnormal",
        "square_root_below_one",
        "log_minimum_subnormal",
        "log_maximum_subnormal",
        "log_minimum_normal",
        "log_minimum_normal_successor",
        "log_one_half",
        "log_inverse_square_root_two",
        "log_one_predecessor",
        "log_one",
        "log_one_successor",
        "log_two",
        "log_ten_successor",
        "log_maximum_finite",
    ];

    internal static byte[] Serialize(
        CapabilityAssessment assessment,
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
            writer.WriteString("assessment_identity", assessment.StrictScalarCapability.AssessmentIdentity);
            writer.WriteString("battery_revision", assessment.StrictScalarCapability.Assessment.BatteryRevision);
            CapabilityEvidenceDtoJson.WriteDeviceKey(writer, assessment.DeviceKey);
            CapabilityEvidenceDtoJson.WriteDtypePredicates(writer, assessment.DtypeRows);
            writer.WriteString(
                "executed_runtime_identity",
                assessment.StrictScalarCapability.Assessment.ExecutedRuntimeIdentity
            );
            WriteFixtureIdentity(writer, assessment.StrictScalarCapability.Assessment.FixtureIdentity);
            writer.WriteString("predicate_id", assessment.StrictScalarCapability.PredicateRegistration.PredicateId);
            writer.WriteBoolean("predicate_value", assessment.StrictScalarCapability.PredicateValue);
            writer.WriteString("producer_identity_sha256", producerIdentitySha256);
            WriteProviderPredicates(writer, assessment);
            if (residentForwardSequence is not null)
            {
                writer.WritePropertyName("resident_forward_sequence");
                JsonSerializer.Serialize(writer, residentForwardSequence);
            }
            writer.WriteString("schema", "kamerton.dotnet_capability_evidence/v1");
            WriteTopologyQueries(writer);
            WriteWitnessResults(writer, assessment.StrictScalarCapability.Assessment.WitnessResults);
            writer.WriteEndObject();
        }

        return ProtocolJson.Canonicalize(buffer.WrittenSpan);
    }

    private static void WriteFixtureIdentity(Utf8JsonWriter writer, StrictMathFixtureIdentity fixture)
    {
        writer.WritePropertyName("fixture_identity");
        writer.WriteStartObject();
        writer.WriteString("byte_count", fixture.ByteCount.ToString(CultureInfo.InvariantCulture));
        writer.WriteString("schema_version", fixture.SchemaVersion);
        writer.WriteString("sha256", fixture.Sha256);
        writer.WriteString("source_path", fixture.SourcePath);
        writer.WriteEndObject();
    }

    private static void WriteProviderPredicates(Utf8JsonWriter writer, CapabilityAssessment assessment)
    {
        writer.WritePropertyName("provider_predicates");
        writer.WriteStartArray();
        foreach (CapabilityPredicateRegistration registration in CapabilityRegistry.PredicateRegistrations)
        {
            if (
                registration.Dtype is not null
                || !string.Equals(
                    registration.ProviderRouteId,
                    CapabilityRegistry.DotNetEducationalStrictScalarSemantics.ProviderRouteId,
                    StringComparison.Ordinal
                )
                || ReferenceEquals(registration, CapabilityRegistry.DotNetEducationalStrictScalarSemantics)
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
            CapabilityAssessment.NotExposedTopologyFactIds,
            CapabilityAssessment.NotExposedReasonCode
        );
    }

    private static void WriteWitnessResults(Utf8JsonWriter writer, ReadOnlySpan<StrictScalarWitnessResult> results)
    {
        writer.WritePropertyName("witness_results");
        writer.WriteStartArray();
        foreach (StrictScalarWitnessResult result in results)
        {
            writer.WriteStartObject();
            writer.WriteString("expected_bits", result.ExpectedBits.ToString("x16", CultureInfo.InvariantCulture));
            writer.WriteString("observed_bits", result.ObservedBits.ToString("x16", CultureInfo.InvariantCulture));
            writer.WriteBoolean("passed", result.Passed);
            writer.WriteString("witness_id", WitnessId(result.WitnessId));
            writer.WriteEndObject();
        }

        writer.WriteEndArray();
    }

    private static string WitnessId(StrictScalarWitnessId value)
    {
        int index = (int)value;
        return index >= 0 && index < WitnessNames.Length
            ? WitnessNames[index]
            : throw new ArgumentOutOfRangeException(nameof(value));
    }
}
