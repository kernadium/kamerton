using System;
using System.Buffers;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Produces the frozen RFC 8785 v1 wire form of one neuron-reset event.</summary>
internal static partial class NeuronResetEventCodec
{
    private const string EventSchema = "kamerton.neuron-reset-event/v1";

    internal static byte[] Encode(NeuronResetEvent? value)
    {
        NeuronResetEvent eventValue = value
            ?? throw new OptimizerException("Neuron-reset event must use its exact type.");
        ArrayBufferWriter<byte> buffer = new();
        using (Utf8JsonWriter writer = new(buffer))
        {
            writer.WriteStartObject();
            writer.WriteString("action_identity_sha256", eventValue.ActionIdentitySha256);
            eventValue.Versions.RequireExact(ConsumedVersions.NeuronResetEvent(eventValue.OptimizerVariant));
            eventValue.Versions.WriteTo(writer);
            writer.WriteString("initialization_event_identity_sha256", eventValue.InitializationEventIdentitySha256);
            writer.WriteString("optimizer_variant", OptimizerVariantContract.GetId(eventValue.OptimizerVariant));
            writer.WriteString("parameter_seed", eventValue.ParameterSeed);
            if (eventValue.PolicyIdentitySha256 is null)
            {
                writer.WriteNull("policy_identity_sha256");
            }
            else
            {
                writer.WriteString("policy_identity_sha256", eventValue.PolicyIdentitySha256);
            }

            writer.WriteString("post_parameter_generation_id", eventValue.PostParameterGenerationId);
            writer.WriteString(
                "post_neuron_reset_generation_ledger_sha256",
                eventValue.PostNeuronResetGenerationLedgerSha256
            );
            writer.WriteString("pre_parameter_generation_id", eventValue.PreParameterGenerationId);
            writer.WriteString(
                "pre_neuron_reset_generation_ledger_sha256",
                eventValue.PreNeuronResetGenerationLedgerSha256
            );
            writer.WriteString("schema", EventSchema);
            writer.WritePropertyName("selected_slices");
            writer.WriteStartArray();
            foreach (NeuronResetEventSlice selectedSlice in eventValue.SelectedSlices)
            {
                WriteSlice(writer, selectedSlice);
            }

            writer.WriteEndArray();
            writer.WriteEndObject();
        }

        try
        {
            return ProtocolJson.Canonicalize(buffer.WrittenSpan);
        }
        catch (JsonException error)
        {
            throw new OptimizerException("Neuron-reset event cannot be represented as RFC 8785 JSON.", error);
        }
    }

    internal static string Hash(ReadOnlySpan<byte> payload)
    {
        return Convert.ToHexStringLower(SHA256.HashData(payload));
    }

    private static void WriteSlice(Utf8JsonWriter writer, NeuronResetEventSlice selectedSlice)
    {
        writer.WriteStartObject();
        writer.WriteString("block_number", selectedSlice.BlockNumber.ToString(CultureInfo.InvariantCulture));
        writer.WriteString(
            "intermediate_index",
            selectedSlice.IntermediateIndex.ToString(CultureInfo.InvariantCulture)
        );
        writer.WriteNumber("neuron_reset_generation", selectedSlice.NeuronResetGeneration);
        writer.WritePropertyName("reset_slice_sha256");
        writer.WriteStartObject();
        writer.WriteString("down_projection_column", selectedSlice.DownProjectionColumnSha256);
        writer.WriteString("gate_projection_row", selectedSlice.GateProjectionRowSha256);
        writer.WriteString("up_projection_row", selectedSlice.UpProjectionRowSha256);
        writer.WriteEndObject();
        writer.WriteString(
            "update_cohort_ordinal",
            selectedSlice.UpdateCohortOrdinal.ToString(CultureInfo.InvariantCulture)
        );
        writer.WriteEndObject();
    }
}
