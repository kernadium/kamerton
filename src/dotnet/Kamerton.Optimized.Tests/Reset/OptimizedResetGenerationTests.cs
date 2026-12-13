using System;
using System.IO;
using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Optimizer.Reset;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Tests.Reset;

/// <summary>
/// Reset-specific event identity is independent from parameter bytes and survives complete native state continuation.
/// </summary>
public sealed class OptimizedResetGenerationTests
{
    /// <summary>
    /// Actual native reset obeys the omitted-key projection for every storage/optimizer representation.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-adam")]
    [InlineData(true, false, Label = "bf16-adam")]
    [InlineData(false, true, Label = "fp32-q8")]
    [InlineData(true, true, Label = "bf16-q8")]
    public void ShouldBindExactEventProjectionWhenNativeResetCompletes(bool bfloat16, bool hybrid)
    {
        // Given: Real existing typed native training state, including threshold-crossing q8 storage.
        // When: The ordinary native reset is executed and its checkpoint is resumed.
        if (bfloat16)
        {
            RequireProjection<BFloat16>(hybrid);
        }
        else
        {
            RequireProjection<float>(hybrid);
        }

        // Then: The typed helper independently checks omitted-key hashing, exact fingerprint, optimizer authority and
        // continuation.
    }

    /// <summary>Identical parameter material cannot erase distinct authenticated action/policy authority.</summary>
    [Theory]
    [InlineData(false, Label = "different-action")]
    [InlineData(true, Label = "different-policy")]
    public void ShouldKeepFingerprintButChangeGenerationWhenResetAuthorityChanges(bool policy)
    {
        // Given: Three identical native starting states, two event authorities and one exact replay.
        OptimizedExecution<float> first = Training<float>();
        OptimizedExecution<float> second = Training<float>();
        OptimizedExecution<float> replay = Training<float>();
        string action = OptimizerFacadeTestContext.ActionSha256;
        string different = new('f', 64);

        // When: Production reset material is identical but the action or policy field differs.
        _ = first.ResetNeurons([new NeuronCoordinate(0, 1)], action, null);
        _ = second.ResetNeurons([new NeuronCoordinate(0, 1)], policy ? action : different, policy ? different : null);
        _ = replay.ResetNeurons([new NeuronCoordinate(0, 1)], action, null);

        // Then: Exact material fingerprints match, event-derived generations distinguish authority, and replay
        // reproduces identity.
        Assert.Equal(Owner(first).Snapshot.Parameters.Fingerprint, Owner(second).Snapshot.Parameters.Fingerprint);
        Assert.NotEqual(first.Snapshot.ParameterGenerationId, second.Snapshot.ParameterGenerationId);
        Assert.Equal(first.Snapshot.ParameterGenerationId, replay.Snapshot.ParameterGenerationId);
        using OptimizedExecutionCheckpoint left = first.DumpState();
        using OptimizedExecutionCheckpoint right = second.DumpState();
        Assert.Equal(Read(left.OpenParameters), Read(right.OpenParameters));
        Assert.Equal(Read(left.OpenOptimizerState), Read(right.OpenOptimizerState));
    }

    /// <summary>
    /// Repeated byte-identical reset material still invalidates old caches and preserves exact resumed authority.
    /// </summary>
    [Fact]
    public void ShouldAdvanceGenerationWhenRepeatedResetMaterialKeepsEveryParameterBit()
    {
        // Given: A completed reset and a native checkpoint resumed before an identical-material second reset.
        OptimizedExecution<float> native = Training<float>();
        OptimizedTrainingState<float> owner = Owner(native);
        ParameterShapePlan plan = ParameterShapePlan.Create(native.ModelConfiguration);
        _ = owner.Reset(Request(native, owner.Snapshot), new OptimizerTestResetProvider(plan));
        OptimizedTrainingSnapshot<float> before = owner.Snapshot;
        using OptimizedExecutionCheckpoint checkpoint = native.DumpState();
        OptimizedExecution<float> resumed = OptimizedExecutionPublicConsumer.Resume<float>(
            checkpoint,
            native.ModelConfiguration,
            native.ExecutionConfiguration,
            native.OptimizerConfiguration!
        );
        TensorViewBinding input = View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        OptimizedGraphForwardResult<float> cached = before.Engine.Forward(Workload(input), input, "pre-reset-cache");
        NeuronResetRequest request = Request(native, before);

        // When: Both owners reset the same slice using the same fixed material and current event authority.
        _ = owner.Reset(request, new OptimizerTestResetProvider(plan));
        _ = Owner(resumed).Reset(Request(resumed, Owner(resumed).Snapshot), new OptimizerTestResetProvider(plan));

        // Then: Exact parameter bits survive while generation/ledger advance, stale cache/replay refuse, and resumed
        // state matches.
        Assert.Equal(before.Parameters.Fingerprint, owner.Snapshot.Parameters.Fingerprint);
        Assert.NotEqual(before.Parameters.ParameterGenerationId, owner.Snapshot.Parameters.ParameterGenerationId);
        Assert.Equal(2, owner.Snapshot.GenerationLedger.GetGenerationOrZero(new NeuronCoordinate(0, 1)));
        Assert.Equal(
            before.OptimizerState.CohortAges.UpdateCount,
            owner.Snapshot.OptimizerState.CohortAges.UpdateCount
        );
        Assert.Throws<KernelException>(() =>
            before.Engine.Backward(Workload(input), cached.ActivationCache, Target<float>(false), "pre-reset-cache")
        );
        Assert.Throws<OptimizerException>(() => owner.Reset(request, new OptimizerUnexpectedResetProvider()));
        using OptimizedExecutionCheckpoint final = native.DumpState();
        using OptimizedExecutionCheckpoint continued = resumed.DumpState();
        Assert.Equal(Read(checkpoint.OpenParameters), Read(final.OpenParameters));
        Assert.Equal(Read(final.OpenOptimizerDescriptor), Read(continued.OpenOptimizerDescriptor));
        Assert.Equal(final.LastResetEventPayload.ToArray(), continued.LastResetEventPayload.ToArray());
    }

    /// <summary>
    /// Completion cannot substitute a generic generation or leak private writes when the reset transaction aborts.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "foreign-completion-generation")]
    [InlineData(true, Label = "late-private-completion-failure")]
    public void ShouldPreserveOwnerAndCacheWhenResetCompletionDoesNotBindItsEvent(bool abort)
    {
        // Given: Current native state/cache and a private write port that fails only after all reset writes.
        OptimizedExecution<float> native = Training<float>();
        OptimizedTrainingState<float> owner = Owner(native);
        OptimizedTrainingSnapshot<float> before = owner.Snapshot;
        TensorViewBinding input = View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        OptimizedGraphForwardResult<float> cache = before.Engine.Forward(Workload(input), input, "retained-cache");
        NeuronResetRequest request = Request(native, before);
        ParameterShapePlan plan = ParameterShapePlan.Create(native.ModelConfiguration);
        using FaultyResetTransaction transaction = new(before.Parameters, abort);

        // When: Existing reset staging encounters a wrong generation or completion exception.
        Assert.Throws<OptimizerException>(() =>
            NeuronResetOperation.Apply(
                plan,
                native.OptimizerConfiguration!,
                request.Authority.ConfigurationSha256,
                request,
                new OptimizerTestResetProvider(plan),
                transaction
            )
        );

        // Then: Neither owner nor source bits/optimizer state change, and the original graph cache remains consumable.
        Assert.True(transaction.WriteCount > 0);
        Assert.Same(before, owner.Snapshot);
        Assert.NotNull(
            before.Engine.Backward(Workload(input), cache.ActivationCache, Target<float>(false), "retained-cache")
        );
        Assert.Empty(before.GenerationLedger.NeuronResetGenerationEntries);
    }

    /// <summary>Canonical event bytes cannot replace the independently retained event digest.</summary>
    [Fact]
    public void ShouldRejectCheckpointWhenResetEventChangesButRetainedIdentityDoesNot()
    {
        // Given: A real complete reset checkpoint and canonical event bytes with a substituted action but the original
        // retained SHA.
        OptimizedExecution<float> native = Training<float>();
        _ = native.ResetNeurons([new NeuronCoordinate(0, 1)], OptimizerFacadeTestContext.ActionSha256, null);
        using OptimizedExecutionCheckpoint checkpoint = native.DumpState();
        JsonObject forged = JsonNode.Parse(checkpoint.LastResetEventPayload)!.AsObject();
        forged["action_identity_sha256"] = new string('f', 64);
        byte[] bytes = ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(forged));
        OptimizedTrainingSnapshot<float> before = Owner(native).Snapshot;

        // When: The existing checkpoint reader authenticates the event against its independently retained identity.
        Assert.Throws<OptimizerException>(() =>
            OptimizedExecution.ResumeTraining<float>(
                native.ModelConfiguration,
                native.ExecutionConfiguration,
                native.OptimizerConfiguration!,
                new OptimizerMemoryBoundedByteSource(Read(checkpoint.OpenParameters)),
                checkpoint.ParameterSha256,
                new OptimizerMemoryBoundedByteSource(Read(checkpoint.OpenOptimizerDescriptor)),
                checkpoint.OptimizerDescriptorSha256,
                new OptimizerMemoryBoundedByteSource(Read(checkpoint.OpenOptimizerState)),
                new OptimizerMemoryBoundedByteSource(Read(checkpoint.OpenGenerationLedger)),
                InitializationRecordCodec.Encode(checkpoint.InitializationRecord),
                bytes,
                checkpoint.LastResetEventSha256
            )
        );

        // Then: Stored identity mismatch refuses without changing the owner; no producer-specific generation formula is
        // inferred.
        Assert.Same(before, Owner(native).Snapshot);
    }

    private static void RequireProjection<TStorage>(bool hybrid)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedExecution<TStorage> native = Training<TStorage>(hybrid);
        OptimizedTrainingSnapshot<TStorage> before = Owner(native).Snapshot;
        _ = native.ResetNeurons([new NeuronCoordinate(0, 1)], OptimizerFacadeTestContext.ActionSha256, null);
        OptimizedTrainingSnapshot<TStorage> after = Owner(native).Snapshot;
        using OptimizedExecutionCheckpoint checkpoint = native.DumpState();
        JsonObject eventValue = JsonNode.Parse(checkpoint.LastResetEventPayload)!.AsObject();
        string observed = eventValue["post_parameter_generation_id"]!.GetValue<string>();
        Assert.True(eventValue.Remove("post_parameter_generation_id"));
        byte[] projection = ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(eventValue));
        using MemoryStream framed = new();
        framed.Write("kamerton.dotnet_optimized.reset-generation/v1\0"u8);
        framed.Write(projection);
        Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(framed.ToArray())), observed);
        Assert.Equal(observed, after.Parameters.ParameterGenerationId.Value);
        Assert.Equal(observed, after.OptimizerState.ParameterGenerationId.Value);
        Assert.NotEqual(before.Parameters.ParameterGenerationId, after.Parameters.ParameterGenerationId);
        Assert.NotEqual(after.Parameters.Fingerprint, after.Parameters.ParameterGenerationId);
        using ParameterGenerationFingerprint fingerprint = new();
        foreach (OptimizedParameterEntry entry in after.Parameters)
        {
            FloatTensor tensor = entry.Tensor.BindDirectBinary32("fingerprint verification");
            fingerprint.Append(entry.Name.CanonicalName, tensor.Shape, tensor.Values);
        }
        Assert.Equal(fingerprint.Complete(after.Parameters.Count), after.Parameters.Fingerprint);
        OptimizedExecution<TStorage> resumed = OptimizedExecutionPublicConsumer.Resume<TStorage>(
            checkpoint,
            native.ModelConfiguration,
            native.ExecutionConfiguration,
            native.OptimizerConfiguration!
        );
        Assert.Equal(after.Parameters.ParameterGenerationId, Owner(resumed).Snapshot.Parameters.ParameterGenerationId);
        Assert.Equal(after.Parameters.Fingerprint, Owner(resumed).Snapshot.Parameters.Fingerprint);
    }

    private static NeuronResetRequest Request<TStorage>(
        OptimizedExecution<TStorage> native,
        OptimizedTrainingSnapshot<TStorage> snapshot
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(native.ModelConfiguration);
        byte[] ledger = NeuronResetGenerationLedgerCodec.Encode(plan, snapshot.GenerationLedger);
        ConfigurationRecord configuration = ConfigurationRecord.Create(
            native.ModelConfiguration,
            null,
            native.OptimizerConfiguration,
            native.ExecutionConfiguration
        );
        return new NeuronResetRequest(
            new OptimizerParameterSourceAdapter(snapshot.Parameters),
            snapshot.OptimizerState,
            NeuronResetMaterialContract.ConfigurationIdentity,
            ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration)),
            snapshot.OptimizerState.ParameterGenerationId,
            snapshot.InitializationRecord.ParameterSeed,
            [new NeuronCoordinate(0, 1)],
            ledger,
            NeuronResetGenerationLedgerCodec.Hash(ledger),
            snapshot.GenerationLedger.InitializationEventIdentitySha256,
            OptimizerFacadeTestContext.ActionSha256,
            null,
            NeuronResetMaterialContract.PrngSemanticsId
        );
    }

    private static byte[] Read(Func<Stream> open)
    {
        return PersistedExecutionInputs.ReadMember(open);
    }

    private sealed class FaultyResetTransaction(OptimizedParameterRegistry source, bool abort)
        : IOptimizerParameterUpdateTransaction,
            IDisposable
    {
        private readonly OptimizerParameterUpdateTransactionAdapter inner = new(source);
        public OptimizerParameterGenerationId SourceParameterGenerationId => inner.SourceParameterGenerationId;
        internal int WriteCount { get; private set; }

        public void WriteParameterBlock(int parameterIndex, ulong elementOffset, ReadOnlySpan<float> values)
        {
            WriteCount++;
            inner.WriteParameterBlock(parameterIndex, elementOffset, values);
        }

        public IOptimizerParameterSource Complete(OptimizerParameterGenerationId? resetGeneration = null)
        {
            IOptimizerParameterSource candidate = inner.Complete(
                abort ? resetGeneration : OptimizerParameterGenerationId.Parse(new string('f', 64))
            );
            return abort ? throw new OptimizerException("Injected failure after private reset completion.") : candidate;
        }

        public void Dispose()
        {
            inner.Dispose();
        }
    }
}
