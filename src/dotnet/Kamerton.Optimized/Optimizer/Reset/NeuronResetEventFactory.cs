using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.Reset;

namespace Kamerton.Optimized.Optimizer.Reset;

/// <summary>Binds and checks the engine's own post-parameter generation of a neuron-reset event.</summary>
internal sealed class NeuronResetEventFactory : INeuronResetEngineEventBinding
{
    /// <summary>
    /// dotnet_optimized reset identity is SHA-256(domain || RFC8785(event with the post-generation member absent)).
    /// </summary>
    public static NeuronResetEvent BindPostGeneration(NeuronResetEvent value)
    {
        using JsonDocument document = JsonDocument.Parse(NeuronResetEventCodec.Encode(value));
        Dictionary<string, JsonElement> projection = document
            .RootElement.EnumerateObject()
            .Where(property => property.Name != "post_parameter_generation_id")
            .ToDictionary(property => property.Name, property => property.Value, StringComparer.Ordinal);
        byte[] canonical = ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(projection));
        using IncrementalHash digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        // Engine-owned domain, not a universal generation formula or a wire-schema addition.
        digest.AppendData("kamerton.dotnet_optimized.reset-generation/v1\0"u8);
        digest.AppendData(canonical);
        string generation = Convert.ToHexStringLower(digest.GetHashAndReset());
        return new NeuronResetEvent(
            value.ActionIdentitySha256,
            value.InitializationEventIdentitySha256,
            value.PolicyIdentitySha256,
            value.ParameterSeed,
            value.OptimizerVariant,
            value.SelectedSlices,
            value.PreParameterGenerationId,
            generation,
            value.PreNeuronResetGenerationLedgerSha256,
            value.PostNeuronResetGenerationLedgerSha256
        );
    }

    internal static void RequirePostGeneration(NeuronResetEvent value)
    {
        if (BindPostGeneration(value).PostParameterGenerationId != value.PostParameterGenerationId)
        {
            throw new OptimizerException(
                "Reset event does not bind its dotnet_optimized acyclic post-generation projection."
            );
        }
    }
}
