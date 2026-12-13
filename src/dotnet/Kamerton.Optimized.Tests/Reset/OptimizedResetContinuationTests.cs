using System;
using System.IO;
using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Optimizer.Reset;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Reset;

/// <summary>
/// Persisted generation is producer authority, while dotnet_optimized's reset derivation governs only newly produced
/// candidates.
/// </summary>
public sealed class OptimizedResetContinuationTests
{
    /// <summary>
    /// A self-consistent foreign-domain generation survives admission, no-op dump and later native continuation.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-target")]
    [InlineData(true, Label = "bf16-target")]
    public void ShouldAdoptPersistedGenerationWhenResetDomainBelongsToAnotherProducer(bool bfloat16)
    {
        // Given: Authenticated reset members with an independently encoded foreign-domain event/generation pair.
        // This is a boundary fixture, not a claim that dotnet_optimized executed another engine's numerical
        // implementation.
        OptimizedExecution<float> source = Training<float>();
        _ = source.ResetNeurons([new NeuronCoordinate(0, 1)], OptimizerFacadeTestContext.ActionSha256, null);
        using OptimizedExecutionCheckpoint checkpoint = source.DumpState();
        JsonObject reset = JsonNode.Parse(checkpoint.LastResetEventPayload)!.AsObject();
        Assert.True(reset.Remove("post_parameter_generation_id"));
        using IncrementalHash digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        digest.AppendData("kamerton.dotnet_educational.reset-generation/v1\0"u8);
        digest.AppendData(ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(reset)));
        string generation = Convert.ToHexStringLower(digest.GetHashAndReset());
        reset["post_parameter_generation_id"] = generation;
        byte[] eventBytes = ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(reset));
        JsonObject descriptor = JsonNode.Parse(Read(checkpoint.OpenOptimizerDescriptor))!.AsObject();
        descriptor["parameter_generation_id"] = generation;
        byte[] descriptorBytes = ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(descriptor));

        // When: The existing public native reader admits the independently authenticated complete persisted state.
        // Then: The typed helper checks unchanged identity, fingerprint, all persisted bytes and actual
        // dotnet_optimized continuation.
        if (bfloat16)
        {
            RequireContinuation<BFloat16>(source, checkpoint, generation, descriptorBytes, eventBytes);
        }
        else
        {
            RequireContinuation<float>(source, checkpoint, generation, descriptorBytes, eventBytes);
        }
    }

    private static void RequireContinuation<TStorage>(
        OptimizedExecution<float> source,
        OptimizedExecutionCheckpoint checkpoint,
        string generation,
        byte[] descriptor,
        byte[] reset
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        string eventSha256 = NeuronResetEventCodec.Hash(reset);
        NeuronResetEvent foreign = NeuronResetEventCodec.Decode(reset, eventSha256);
        Assert.Throws<OptimizerException>(() => NeuronResetEventFactory.RequirePostGeneration(foreign));
        OptimizedExecution<TStorage> resumed = OptimizedExecution.ResumeTraining<TStorage>(
            source.ModelConfiguration,
            Execution<TStorage>(),
            source.OptimizerConfiguration!,
            new OptimizerMemoryBoundedByteSource(Read(checkpoint.OpenParameters)),
            checkpoint.ParameterSha256,
            new OptimizerMemoryBoundedByteSource(descriptor),
            Convert.ToHexStringLower(SHA256.HashData(descriptor)),
            new OptimizerMemoryBoundedByteSource(Read(checkpoint.OpenOptimizerState)),
            new OptimizerMemoryBoundedByteSource(Read(checkpoint.OpenGenerationLedger)),
            InitializationRecordCodec.Encode(checkpoint.InitializationRecord),
            reset,
            eventSha256
        );
        Assert.Equal(generation, resumed.Snapshot.ParameterGenerationId.Value);
        Assert.Equal(Owner(source).Snapshot.Parameters.Fingerprint, Owner(resumed).Snapshot.Parameters.Fingerprint);
        using OptimizedExecutionCheckpoint adopted = resumed.DumpState();
        Assert.Equal(checkpoint.ConfigurationSha256, adopted.ConfigurationSha256);
        Assert.Equal(descriptor, Read(adopted.OpenOptimizerDescriptor));
        Assert.Equal(Read(checkpoint.OpenParameters), Read(adopted.OpenParameters));
        Assert.Equal(Read(checkpoint.OpenOptimizerState), Read(adopted.OpenOptimizerState));
        Assert.Equal(Read(checkpoint.OpenGenerationLedger), Read(adopted.OpenGenerationLedger));
        Assert.Equal(reset, adopted.LastResetEventPayload.ToArray());
        TensorViewBinding input = View<TStorage>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        _ = resumed.TrainStep(Workload(input), input, Target<TStorage>(false), "after-foreign-reset");
        using OptimizedExecutionCheckpoint trained = resumed.DumpState();
        Assert.NotEqual(generation, trained.ParameterGenerationId.Value);
        Assert.Equal(reset, trained.LastResetEventPayload.ToArray());
        OptimizedExecution<TStorage> continued = OptimizedExecutionPublicConsumer.Resume<TStorage>(
            trained,
            source.ModelConfiguration,
            Execution<TStorage>(),
            source.OptimizerConfiguration!
        );
        _ = continued.ResetNeurons([new NeuronCoordinate(0, 1)], OptimizerFacadeTestContext.ActionSha256, null);
        NeuronResetEventFactory.RequirePostGeneration(Owner(continued).Snapshot.LastResetEvent!);
        Assert.NotEqual(trained.ParameterGenerationId, continued.Snapshot.ParameterGenerationId);
    }

    private static byte[] Read(Func<Stream> open)
    {
        return PersistedExecutionInputs.ReadMember(open);
    }
}
