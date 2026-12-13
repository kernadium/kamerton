using System;
using System.IO;
using System.Linq;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.ActivationCaches;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Tests.Executions;
using Kamerton.Educational.Tests.Forward;
using Kamerton.TensorPack;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.ActivationCaches;

/// <summary>
/// Checks the exact dotnet_educational cache inventory and native restoration without a second forward execution.
/// </summary>
public sealed class ActivationCacheArtifactTests
{
    /// <summary>
    /// Each execution/loss combination preserves its original retained values and resulting backward tensors.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-mse")]
    [InlineData(false, true, Label = "fp32-cross-entropy")]
    [InlineData(true, false, Label = "bf16-mse")]
    [InlineData(true, true, Label = "bf16-cross-entropy")]
    public void ShouldPreserveNativeBackwardWhenCacheBytesAreRestored(bool bfloat16, bool crossEntropy)
    {
        // Given: A real native forward with the configured raw-gate cache and independent serialized bytes.
        ActivationCacheTestContext context = new(bfloat16, crossEntropy);
        byte[] bytes = context.Capture();
        ActivationCache decoded = context.Restore(bytes);
        EducationalExecution restoredOwner = context.CreateGraph();

        // When: The private decoded cache is adopted without calling forward on the destination owner.
        EducationalExecutionForwardResult restored = restoredOwner.RestoreActivationCache(context.Workload, decoded);
        EducationalExecutionBackwardResult actual = restoredOwner.Backward(
            context.Workload,
            restored,
            context.Target,
            context.Batch.Value
        );
        EducationalExecutionBackwardResult expected = context.Owner.Backward(
            context.Workload,
            context.Forward,
            context.Target,
            context.Batch.Value
        );

        // Then: Every backward tensor is bit-identical, including the selected storage dtype and complete FP32
        // gradients.
        Assert.Equal(BitConverter.SingleToUInt32Bits(expected.Loss), BitConverter.SingleToUInt32Bits(actual.Loss));
        Assert.Equal(
            ForwardTensorArtifacts.Capture("input_gradient", expected.InputGradient),
            ForwardTensorArtifacts.Capture("input_gradient", actual.InputGradient)
        );
        Assert.Equal(expected.Gradients.Keys, actual.Gradients.Keys);
        foreach (string name in expected.Gradients.Keys)
        {
            Assert.Equal(
                ForwardTensorArtifacts.Capture(name, expected.Gradients[name]),
                ForwardTensorArtifacts.Capture(name, actual.Gradients[name])
            );
        }

        Assert.Throws<OperatorException>(() =>
            restoredOwner.Backward(context.Workload, restored, context.Target, context.Batch.Value)
        );
    }

    /// <summary>
    /// The educational cache retains FP32 statistics and raw gates, never canonical FP64 statistics or a SiLU cache.
    /// </summary>
    [Fact]
    public void ShouldPreserveTheNativeInventoryWhenBfloat16CacheIsSerialized()
    {
        // Given: One native BF16 forward cache, including its actual retained RMS statistics.
        ActivationCacheTestContext context = new(bfloat16: true);
        TensorPackRecord[] records = context.Records();

        // When: The exact captured bytes are decoded and re-encoded independently.
        byte[] bytes = TensorPackCodec.WriteTensorPack(records);
        ActivationCache restored = context.Restore(bytes);
        byte[] roundTrip = TensorPackCodec.WriteTensorPack(
            ActivationCacheArtifacts.Capture(context.Configuration, context.Execution, restored)
        );

        // Then: No retained value was rounded/widened, no producer-private record is missing, and no consumed bit is
        // serialized.
        Assert.Equal(bytes, roundTrip);
        Assert.Equal(13 + 9 * context.Configuration.ModelConfiguration.BlockCount, records.Length);
        Assert.Contains(records, record => record.Name == "input");
        Assert.Contains(records, record => record.Name == "blocks.00000000.normalization_scale");
        Assert.DoesNotContain(records, record =>
            record.Name == "input_tensor" || record.Name.Contains(".normalization.", StringComparison.Ordinal)
        );
        Assert.Equal(
            ElementDType.Binary32,
            records.Single(record => record.Name == "final_normalization.mean_square").DType
        );
        Assert.Equal(
            ElementDType.Binary32,
            records.Single(record => record.Name == "final_normalization.inverse_root_mean_square").DType
        );
        Assert.Equal(
            ElementDType.BFloat16,
            records.Single(record => record.Name == "blocks.00000000.gate_projection").DType
        );
        Assert.DoesNotContain(records, record =>
            record.Name.Contains("silu", StringComparison.Ordinal)
            || record.Name.Contains("consumed", StringComparison.Ordinal)
            || record.Name.Contains("target", StringComparison.Ordinal)
        );
    }

    /// <summary>
    /// Metadata joins are checked before adoption; failure cannot replace an owner's prior forward cache.
    /// </summary>
    [Theory]
    [InlineData("generation", Label = "wrong-generation")]
    [InlineData("batch", Label = "wrong-batch")]
    [InlineData("configuration", Label = "wrong-complete-configuration")]
    [InlineData("record", Label = "missing-native-record")]
    public void ShouldPreservePriorCacheWhenSerializedIdentityIsWrong(string mutation)
    {
        // Given: A live owner with backward authority, plus independently modified snapshot bytes.
        ActivationCacheTestContext context = new();
        TensorPackRecord[] records = context.Records();
        if (mutation == "record")
        {
            records = [.. records.Where(record => record.Name != "final_normalization.normalized_residual_stream")];
        }
        else
        {
            string name = mutation switch
            {
                "generation" => "metadata.parameter_generation_id",
                "batch" => "metadata.batch_identity",
                _ => "metadata.configuration_sha256",
            };
            int index = Array.FindIndex(records, record => record.Name == name);
            byte[] payload = records[index].Payload.ToArray();
            payload[0] = payload[0] == (byte)'a' ? (byte)'b' : (byte)'a';
            records[index] = new TensorPackRecord(name, ElementDType.Unsigned8, records[index].Dimensions, payload);
        }

        // When: Restoration encounters a well-formed but incompatible identity or inventory.
        byte[] bytes = TensorPackCodec.WriteTensorPack(records);
        Assert.Throws<ArgumentException>(() => context.Restore(bytes));

        // Then: The original owner's cache remains usable with its original parameters and workload.
        Assert.NotNull(context.Owner.Backward(context.Workload, context.Forward, context.Target, context.Batch.Value));
    }

    /// <summary>
    /// Byte-integrity and non-finite refusals happen before the owner's numerical backward authority is touched.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "wrong-file-digest")]
    [InlineData(true, Label = "nonfinite-native-statistic")]
    public void ShouldPreservePriorCacheWhenSnapshotAuthenticationFails(bool nonfinite)
    {
        // Given: Immutable serialized native cache bytes with either a wrong digest or a non-finite FP32 statistic.
        ActivationCacheTestContext context = new();
        TensorPackRecord[] records = context.Records();
        if (nonfinite)
        {
            int index = Array.FindIndex(records, record => record.Name == "final_normalization.mean_square");
            records[index] = ForwardOperationTestContext.Floating(records[index].Name, [1], [float.PositiveInfinity]);
        }

        byte[] bytes = TensorPackCodec.WriteTensorPack(records);

        // When: Authentication and finite validation precede private native adoption.
        if (nonfinite)
        {
            Assert.Throws<NonFiniteException>(() => context.Restore(bytes));
        }
        else
        {
            Assert.Throws<TensorPackFormatException>(() => context.Restore(bytes, new string('0', 64)));
        }

        // Then: Neither malformed payload consumed the original owner's live cache.
        Assert.NotNull(context.Owner.Backward(context.Workload, context.Forward, context.Target, context.Batch.Value));
    }

    /// <summary>
    /// Numerical failure consumes one restored authority, while immutable snapshot bytes remain replayable.
    /// </summary>
    [Fact]
    public void ShouldConsumeOnlyTheRestoredAuthorityWhenBackwardNumericsFail()
    {
        // Given: A correctly restored cache and finite target values whose MSE squares overflow FP32.
        ActivationCacheTestContext context = new();
        byte[] bytes = context.Capture();
        EducationalExecution owner = context.CreateGraph();
        EducationalExecutionForwardResult restored = owner.RestoreActivationCache(
            context.Workload,
            context.Restore(bytes)
        );
        TensorView target = EducationalExecutionTestContext.Values([float.MaxValue, float.MaxValue], 1, 2);

        // When: Numerical backward starts and refuses non-finite arithmetic after target/cache admission.
        Assert.Throws<NonFiniteException>(() =>
            owner.Backward(context.Workload, restored, target, context.Batch.Value)
        );

        // Then: That authority is terminal, but a fresh immutable-byte restore does not contain a hidden consumed flag.
        Assert.Throws<OperatorException>(() =>
            owner.Backward(context.Workload, restored, context.Target, context.Batch.Value)
        );
        EducationalExecutionForwardResult retry = owner.RestoreActivationCache(
            context.Workload,
            context.Restore(bytes)
        );
        Assert.NotNull(owner.Backward(context.Workload, retry, context.Target, context.Batch.Value));
    }

    /// <summary>The native adoption boundary refuses owner mismatches before invalidating either live cache.</summary>
    [Theory]
    [InlineData("generation", Label = "other-parameter-generation")]
    [InlineData("profile", Label = "other-execution-profile")]
    [InlineData("workload", Label = "other-loss-workload")]
    public void ShouldPreserveBothOwnersWhenNativeCacheAdoptionIsIncompatible(string mismatch)
    {
        // Given: Two live owners differing in exactly generation, execution profile or workload.
        ActivationCacheTestContext original = new();
        ActivationCacheTestContext other = new(
            bfloat16: mismatch == "profile",
            crossEntropy: mismatch == "workload",
            parameterSeed: mismatch == "generation" ? 0x124UL : 0x123UL
        );

        // When: The final native adoption boundary sees an incompatible private cache.
        if (mismatch == "profile")
        {
            Assert.Throws<ArgumentException>(() =>
                original.Owner.RestoreActivationCache(original.Workload, other.Forward.ActivationCache!)
            );
        }
        else
        {
            Assert.Throws<OperatorException>(() =>
                original.Owner.RestoreActivationCache(original.Workload, other.Forward.ActivationCache!)
            );
        }

        // Then: Neither owner's parameters or latest backward authority was changed by the refusal.
        Assert.NotNull(
            original.Owner.Backward(original.Workload, original.Forward, original.Target, original.Batch.Value)
        );
        Assert.NotNull(other.Owner.Backward(other.Workload, other.Forward, other.Target, other.Batch.Value));
    }
}

internal sealed class ActivationCacheTestContext
{
    internal ActivationCacheTestContext(bool bfloat16 = false, bool crossEntropy = false, ulong parameterSeed = 0x123UL)
    {
        Workload = EducationalExecutionTestContext.Workload(crossEntropy);
        ModelConfiguration model = EducationalExecutionTestContext.Model();
        Execution = EducationalExecutionTestContext.Profile(bfloat16);
        AdmittedConfiguration basis = EducationalExecutionTestContext.Configuration(
            model,
            EducationalExecutionTestContext.Optimizer(),
            bfloat16
        );
        byte[] configuration = ConfigurationCodec.Serialize(
            new ConfigurationRecord(
                AdmittedConfiguration.ContractId,
                model,
                Workload,
                null,
                basis.ExecutionConfiguration
            )
        );
        Configuration = AdmittedConfiguration.Admit(
            configuration,
            configuration.Length,
            ConfigurationCodec.ComputeSha256(configuration)
        );
        Owner = EducationalExecutionTestContext.InitializedGraph(
            model,
            EducationalExecutionTestContext.Execution(bfloat16),
            parameterSeed
        );
        Target = EducationalExecutionTestContext.Target(crossEntropy);
        Forward = Owner.Forward(
            Workload,
            EducationalExecutionTestContext.Input(),
            Batch.Value,
            Target,
            retainActivationCache: true
        );
    }

    internal AdmittedConfiguration Configuration { get; }
    internal ValidatedExecutionConfiguration Execution { get; }
    internal WorkloadConfiguration Workload { get; }
    internal BatchIdentity Batch { get; } = BatchIdentity.Parse("cache-batch");
    internal EducationalExecution Owner { get; }
    internal EducationalExecutionForwardResult Forward { get; }
    internal TensorView Target { get; }

    internal TensorPackRecord[] Records()
    {
        return ActivationCacheArtifacts.Capture(Configuration, Execution, Forward.ActivationCache!);
    }

    internal byte[] Capture()
    {
        return TensorPackCodec.WriteTensorPack(Records());
    }

    internal ActivationCache Restore(byte[] bytes, string? sha256 = null)
    {
        using MemoryStream source = new(bytes, writable: false);
        return ActivationCacheArtifacts.Restore(
            Configuration,
            Execution,
            Owner.Snapshot.ParameterGenerationId,
            Batch,
            source,
            (ulong)bytes.Length,
            sha256 ?? TensorPackCodec.HashTensorPack(bytes)
        );
    }

    internal EducationalExecution CreateGraph()
    {
        return EducationalExecution.CreateGraph(
            Configuration.ModelConfiguration,
            Owner.ExecutionConfiguration,
            Owner.Snapshot.Parameters
        );
    }
}
