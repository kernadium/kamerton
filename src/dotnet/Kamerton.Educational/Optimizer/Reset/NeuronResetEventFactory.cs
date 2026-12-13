using System;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.Reset;

namespace Kamerton.Educational.Optimizer.Reset;

/// <summary>Binds the engine's own post-parameter generation to a neuron-reset event.</summary>
internal sealed class NeuronResetEventFactory : INeuronResetEngineEventBinding
{
    /// <summary>
    /// PROTOCOL reset generation: domain followed by the complete canonical event with the post-generation key omitted.
    /// </summary>
    public static NeuronResetEvent BindPostGeneration(NeuronResetEvent projection)
    {
        JsonObject value = JsonNode.Parse(NeuronResetEventCodec.Encode(projection))!.AsObject();
        value.Remove("post_parameter_generation_id");
        byte[] acyclic = ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(value));
        using IncrementalHash digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        // dotnet_educational-owned domain, not a cross-engine constant or a new event field.
        digest.AppendData("kamerton.dotnet_educational.reset-generation/v1\0"u8);
        digest.AppendData(acyclic);
        string generation = Convert.ToHexStringLower(digest.GetHashAndReset());
        return new NeuronResetEvent(
            projection.ActionIdentitySha256,
            projection.InitializationEventIdentitySha256,
            projection.PolicyIdentitySha256,
            projection.ParameterSeed,
            projection.OptimizerVariant,
            projection.SelectedSlices,
            projection.PreParameterGenerationId,
            generation,
            projection.PreNeuronResetGenerationLedgerSha256,
            projection.PostNeuronResetGenerationLedgerSha256
        );
    }
}
