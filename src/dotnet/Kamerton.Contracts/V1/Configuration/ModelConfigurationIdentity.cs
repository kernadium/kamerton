using System;
using System.Buffers;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1.CanonicalJson;

namespace Kamerton.Contracts.V1.Configuration;

/// <summary>The one closed model-identity projection, independent of workload, initialization and execution.</summary>
internal static class ModelConfigurationIdentity
{
    internal static string ComputeSha256(ModelConfiguration model)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArrayBufferWriter<byte> buffer = new();
        using (Utf8JsonWriter writer = new(buffer))
        {
            writer.WriteStartObject();
            writer.WriteString("projection_name", "model_sha256");
            writer.WriteString("model_graph_semantics_id", "residual_swiglu_mlp_v1");
            writer.WriteNumber("input_width", model.InputWidth);
            writer.WriteNumber("model_width", model.ModelWidth);
            writer.WriteNumber("intermediate_width", model.IntermediateWidth);
            writer.WriteNumber("block_count", model.BlockCount);
            writer.WriteNumber("output_width", model.OutputWidth);
            writer.WriteBoolean("output_bias", model.OutputBias);
            CanonicalJsonNumbers.WriteNumber(writer, "rms_epsilon", model.RmsEpsilon);
            writer.WriteEndObject();
        }

        return Convert.ToHexStringLower(SHA256.HashData(ProtocolJson.Canonicalize(buffer.WrittenSpan)));
    }
}
