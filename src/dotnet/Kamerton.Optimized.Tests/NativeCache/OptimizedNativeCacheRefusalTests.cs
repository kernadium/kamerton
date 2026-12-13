using System;
using System.IO;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Cache;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.TensorPack;
using Xunit;
using static Kamerton.Optimized.Tests.NativeCache.OptimizedNativeCachePersistenceTests;

namespace Kamerton.Optimized.Tests.NativeCache;

/// <summary>Native-cache refusals preserve both live authority and subsequent kernel sequences.</summary>
public sealed class OptimizedNativeCacheRefusalTests
{
    /// <summary>Typed malformed, identity, and nonfinite refusals remain atomic on both storage routes.</summary>
    [Theory]
    [InlineData("checksum", false, Label = "fp32-checksum")]
    [InlineData("checksum", true, Label = "bf16-checksum")]
    [InlineData("missing", false, Label = "fp32-missing")]
    [InlineData("missing", true, Label = "bf16-missing")]
    [InlineData("extra", false, Label = "fp32-extra")]
    [InlineData("extra", true, Label = "bf16-extra")]
    [InlineData("dtype", false, Label = "fp32-dtype")]
    [InlineData("dtype", true, Label = "bf16-dtype")]
    [InlineData("shape", false, Label = "fp32-shape")]
    [InlineData("shape", true, Label = "bf16-shape")]
    [InlineData("configuration_sha256", false, Label = "fp32-configuration-sha256")]
    [InlineData("configuration_sha256", true, Label = "bf16-configuration-sha256")]
    [InlineData("parameter_fingerprint_sha256", false, Label = "fp32-parameter-fingerprint-sha256")]
    [InlineData("parameter_fingerprint_sha256", true, Label = "bf16-parameter-fingerprint-sha256")]
    [InlineData("parameter_generation_id", false, Label = "fp32-parameter-generation-id")]
    [InlineData("parameter_generation_id", true, Label = "bf16-parameter-generation-id")]
    [InlineData("batch_identity", false, Label = "fp32-batch-identity")]
    [InlineData("batch_identity", true, Label = "bf16-batch-identity")]
    [InlineData("normalization_scale", false, Label = "fp32-normalization-scale")]
    [InlineData("normalization_scale", true, Label = "bf16-normalization-scale")]
    [InlineData("input_nonfinite", false, Label = "fp32-input-nonfinite")]
    [InlineData("input_nonfinite", true, Label = "bf16-input-nonfinite")]
    [InlineData("output_nonfinite", false, Label = "fp32-output-nonfinite")]
    [InlineData("output_nonfinite", true, Label = "bf16-output-nonfinite")]
    [InlineData("snapshot_type", false, Label = "fp32-snapshot-type")]
    [InlineData("snapshot_type", true, Label = "bf16-snapshot-type")]
    [InlineData("truncated", false, Label = "fp32-truncated")]
    [InlineData("truncated", true, Label = "bf16-truncated")]
    [InlineData("weight", false, Label = "fp32-weight")]
    [InlineData("weight", true, Label = "bf16-weight")]
    public void ShouldPreserveLiveAuthorityAndSequencesWhenRestoreIsRefused(string mutation, bool bf16)
    {
        // Given: A real persisted cache and matching native control.
        ConfigurationRecord configuration = OptimizedNativeCachePersistenceTests.Configuration(bf16, true, false);

        // When: Restore is refused for a deliberately corrupted inventory or binding.
        // Then: The precise refusal and subsequent backward authority/sequences match the control.
        if (bf16)
        {
            Refusal<BFloat16>(configuration, mutation);
        }
        else
        {
            Refusal<float>(configuration, mutation);
        }
    }

    /// <summary>Workload mismatches and consumed exports cannot bypass native cache lifetime rules.</summary>
    [Theory]
    [InlineData(false, Label = "restore-workload")]
    [InlineData(true, Label = "export-workload")]
    public void ShouldRejectWhenWorkloadDiffers(bool export)
    {
        // Given: Valid native bytes and one current live cache.
        ConfigurationRecord configuration = OptimizedNativeCachePersistenceTests.Configuration(false, true, false);
        OptimizedGraphEngine<float> engine = Engine<float>(configuration);
        WorkloadConfiguration workload = configuration.WorkloadConfiguration!;
        OptimizedActivationCache<float> cache = engine
            .Forward(workload, View<float>([3, 4, 2, -1]), "native")
            .ActivationCache;
        byte[] bytes = Save(engine, configuration, cache);
        WorkloadConfiguration wrong = new(workload.BatchSize + 1, workload.LossIdentity);
        using MemoryStream source = new(bytes, writable: false);

        // When: Either persistence entry point receives a different workload.
        ArgumentException error = export
            ? Assert.Throws<ArgumentException>(() => engine.ExportActivationCache(wrong, cache, "native"))
            : Assert.Throws<ArgumentException>(() =>
                engine.RestoreActivationCache(
                    wrong,
                    source,
                    (ulong)bytes.Length,
                    TensorPackCodec.HashTensorPack(bytes),
                    "native"
                )
            );

        // Then: The exact workload refusal leaves the original cache usable and consumed export is refused.
        Assert.Equal("Native cache persistence requires the complete configured workload.", error.Message);
        engine.Backward(workload, cache, View<float>([0, 0, 0, 0]), "native");
        Assert.Equal(
            KernelException.StaleOrMissingCache,
            Assert.Throws<KernelException>(() => engine.ExportActivationCache(workload, cache, "native")).Code
        );
    }

    /// <summary>BF16 payloads are not silently converted for an FP32 cache owner.</summary>
    [Fact]
    public void ShouldRejectWhenCacheStorageRouteDiffers()
    {
        // Given: A complete BF16 cache and a live FP32 graph cache with matching model dimensions.
        ConfigurationRecord configuration = OptimizedNativeCachePersistenceTests.Configuration(true, true, false);
        OptimizedGraphEngine<BFloat16> producer = Engine<BFloat16>(configuration);
        WorkloadConfiguration workload = configuration.WorkloadConfiguration!;
        OptimizedActivationCache<BFloat16> cache = producer
            .Forward(workload, View<BFloat16>([3, 4, 2, -1]), "native")
            .ActivationCache;
        byte[] bytes = Save(producer, configuration, cache);
        OptimizedGraphEngine<float> consumer = Engine<float>(
            OptimizedNativeCachePersistenceTests.Configuration(false, true, false)
        );
        OptimizedActivationCache<float> live = consumer
            .Forward(workload, View<float>([3, 4, 2, -1]), "native")
            .ActivationCache;

        // When: The FP32 owner attempts restoration of BF16 retained bytes.
        using MemoryStream source = new(bytes, writable: false);
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            consumer.RestoreActivationCache(
                workload,
                source,
                (ulong)bytes.Length,
                TensorPackCodec.HashTensorPack(bytes),
                "native"
            )
        );

        // Then: The typed inventory refuses; the existing FP32 cache remains valid.
        Assert.Equal("Native cache record differs from the complete typed inventory.", error.Message);
        Assert.NotNull(consumer.Backward(workload, live, View<float>([0, 0, 0, 0]), "native"));
    }

    private static void Refusal<TStorage>(ConfigurationRecord configuration, string mutation)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedGraphEngine<TStorage> engine = Engine<TStorage>(configuration);
        OptimizedGraphEngine<TStorage> control = Engine<TStorage>(configuration);
        WorkloadConfiguration workload = configuration.WorkloadConfiguration!;
        TensorViewBinding input = View<TStorage>([3, 4, 2, -1]);
        OptimizedActivationCache<TStorage> cache = engine.Forward(workload, input, "native").ActivationCache;
        OptimizedActivationCache<TStorage> baseline = control.Forward(workload, input, "native").ActivationCache;
        byte[] bytes = Save(engine, configuration, cache);
        OptimizedCacheLayout layout = new(configuration, engine.Parameters, "native", FloatTensor<TStorage>.DataType);
        TensorPackRecord[] records = TensorPackCodec.ReadTensorPack(
            bytes,
            TensorPackCodec.HashTensorPack(bytes),
            layout.Budget()
        );
        byte[] changed = Mutate(records, mutation);
        string digest = mutation == "checksum" ? new string('0', 64) : TensorPackCodec.HashTensorPack(changed);
        using MemoryStream source = new(changed, writable: false);
        Exception error = Assert.Throws(ExpectedFailure(mutation), () =>
            engine.RestoreActivationCache(workload, source, (ulong)changed.Length, digest, "native")
        );
        if (mutation.EndsWith("_nonfinite", StringComparison.Ordinal))
        {
            Assert.Equal(KernelException.NonFinite, ((KernelException)error).Code);
        }

        if (layout.Metadata.ContainsKey("metadata." + mutation))
        {
            Assert.Equal("Native cache identity differs: metadata." + mutation + ".", error.Message);
        }

        TensorViewBinding target = View<TStorage>([0, 0, 0, 0]);
        OptimizedGraphBackwardResult<TStorage> expected = control.Backward(workload, baseline, target, "native");
        OptimizedGraphBackwardResult<TStorage> actual = engine.Backward(workload, cache, target, "native");
        Assert.Equal(
            expected.Receipt.LeafReceipts.Select(receipt => receipt.CacheSequence),
            actual.Receipt.LeafReceipts.Select(receipt => receipt.CacheSequence)
        );
        Assert.Equal(expected.Loss.Values.ToArray(), actual.Loss.Values.ToArray());
    }

    private static Type ExpectedFailure(string mutation)
    {
        return mutation is "checksum" or "extra" or "truncated" ? typeof(TensorPackFormatException)
            : mutation.EndsWith("_nonfinite", StringComparison.Ordinal) ? typeof(KernelException)
            : typeof(ArgumentException);
    }

    private static byte[] Mutate(TensorPackRecord[] records, string mutation)
    {
        if (mutation == "missing")
        {
            return TensorPackCodec.WriteTensorPack(records.Skip(1));
        }
        if (mutation == "extra")
        {
            return TensorPackCodec.WriteTensorPack(
                records.Append(new TensorPackRecord("unexpected", ElementDType.Unsigned8, [1], [0]))
            );
        }
        if (mutation == "truncated")
        {
            return TensorPackCodec.WriteTensorPack(records)[..^1];
        }

        string name = RecordName(mutation);
        int index = Array.FindIndex(records, record => record.Name == name);
        TensorPackRecord record = records[index];
        byte[] payload = record.Payload.ToArray();
        if (mutation.EndsWith("_nonfinite", StringComparison.Ordinal))
        {
            int width = ElementDTypeContract.GetByteCount(record.DType);
            Array.Clear(payload, 0, width);
            payload[width - 2] = 128;
            payload[width - 1] = 127;
        }
        else
        {
            payload[0] ^= 1;
        }

        ElementDType dtype = mutation == "dtype" ? ElementDType.Unsigned8 : record.DType;
        ulong[] shape =
            mutation == "dtype" ? [(ulong)payload.Length]
            : mutation == "shape" ? [record.ElementCount]
            : record.Dimensions.ToArray();
        records[index] = new TensorPackRecord(record.Name, dtype, shape, payload);
        return TensorPackCodec.WriteTensorPack(records);
    }

    private static string RecordName(string mutation)
    {
        return mutation switch
        {
            "normalization_scale" => "final_normalization.normalization_scale",
            "weight" => "output_projection.weight",
            "output_nonfinite" => "output",
            "input_nonfinite" or "dtype" or "shape" or "checksum" => "input",
            _ => "metadata." + mutation,
        };
    }
}
