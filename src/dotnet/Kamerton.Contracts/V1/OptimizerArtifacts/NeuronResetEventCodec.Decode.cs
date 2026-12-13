using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

internal static partial class NeuronResetEventCodec
{
    internal static NeuronResetEvent Decode(ReadOnlySpan<byte> payload, string expectedSha256)
    {
        try
        {
            using JsonDocument document = InitializationJson.Authenticate(payload, payload.Length, expectedSha256);
            JsonElement root = document.RootElement;
            InitializationJson.RequireFields(
                root,
                [
                    "action_identity_sha256",
                    "spec_versions",
                    "file_format_versions",
                    "protocol_versions",
                    "initialization_event_identity_sha256",
                    "optimizer_variant",
                    "parameter_seed",
                    "policy_identity_sha256",
                    "post_parameter_generation_id",
                    "post_neuron_reset_generation_ledger_sha256",
                    "pre_parameter_generation_id",
                    "pre_neuron_reset_generation_ledger_sha256",
                    "schema",
                    "selected_slices",
                ]
            );
            RequireText(root, "schema", EventSchema);
            JsonElement policy = root.GetProperty("policy_identity_sha256");
            NeuronResetEvent value = new(
                Text(root, "action_identity_sha256"),
                Text(root, "initialization_event_identity_sha256"),
                policy.ValueKind == JsonValueKind.Null ? null : InitializationJson.ReadString(policy),
                Text(root, "parameter_seed"),
                OptimizerVariantContract.ParseId(Text(root, "optimizer_variant")),
                ReadSlices(root.GetProperty("selected_slices")),
                Text(root, "pre_parameter_generation_id"),
                Text(root, "post_parameter_generation_id"),
                Text(root, "pre_neuron_reset_generation_ledger_sha256"),
                Text(root, "post_neuron_reset_generation_ledger_sha256"),
                ConsumedVersions.FromRecord(root)
            );
            return Encode(value).AsSpan().SequenceEqual(payload)
                ? value
                : throw new OptimizerException("Neuron-reset event disagrees with its typed values.");
        }
        catch (Exception error)
            when (error
                    is ArgumentException
                        or JsonException
                        or FormatException
                        or InvalidOperationException
                        or OverflowException
                        or OptimizerConfigurationException
            )
        {
            throw new OptimizerException("Persisted neuron-reset event is invalid.", error);
        }
    }

    private static List<NeuronResetEventSlice> ReadSlices(JsonElement value)
    {
        if (value.ValueKind != JsonValueKind.Array)
        {
            throw new OptimizerException("Neuron-reset selected_slices must be an array.");
        }

        List<NeuronResetEventSlice> slices = [];
        foreach (JsonElement slice in value.EnumerateArray())
        {
            InitializationJson.RequireFields(
                slice,
                [
                    "block_number",
                    "intermediate_index",
                    "neuron_reset_generation",
                    "reset_slice_sha256",
                    "update_cohort_ordinal",
                ]
            );
            JsonElement hashes = slice.GetProperty("reset_slice_sha256");
            InitializationJson.RequireFields(
                hashes,
                ["down_projection_column", "gate_projection_row", "up_projection_row"]
            );
            int generation = slice.GetProperty("neuron_reset_generation").GetInt32();
            slices.Add(
                new NeuronResetEventSlice(
                    checked((int)Decimal(slice, "block_number")),
                    checked((int)Decimal(slice, "intermediate_index")),
                    Decimal(slice, "update_cohort_ordinal"),
                    generation,
                    Text(hashes, "up_projection_row"),
                    Text(hashes, "gate_projection_row"),
                    Text(hashes, "down_projection_column")
                )
            );
        }

        return slices;
    }

    private static ulong Decimal(JsonElement owner, string field)
    {
        string text = Text(owner, field);
        return
            ulong.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out ulong value)
            && string.Equals(text, value.ToString(CultureInfo.InvariantCulture), StringComparison.Ordinal)
            ? value
            : throw new OptimizerException($"Neuron-reset {field} must be canonical unsigned decimal.");
    }

    private static string Text(JsonElement owner, string field)
    {
        return InitializationJson.ReadString(owner.GetProperty(field));
    }

    private static void RequireText(JsonElement owner, string field, string expected)
    {
        if (!string.Equals(Text(owner, field), expected, StringComparison.Ordinal))
        {
            throw new OptimizerException($"Neuron-reset {field} identity is unsupported.");
        }
    }
}
