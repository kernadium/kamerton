using System;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Cache;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Tests.BFloat16Route;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.TensorPack;
using Xunit;
using static Kamerton.Optimized.Tests.Kernels.OptimizedKernelTestContext;

namespace Kamerton.Optimized.Tests.NativeCache;

/// <summary>Native-only persisted dotnet_optimized caches retain exact math and local one-use authority.</summary>
public sealed class OptimizedNativeCachePersistenceTests
{
    /// <summary>Emitted records retain exact canonical semantic stems and existing structural names.</summary>
    [Fact]
    public void ShouldUseCanonicalVocabularyWhenNativeCacheIsExported()
    {
        // Given: A dense two-block cache whose inventory contains every native retained role.
        ConfigurationRecord configuration = Configuration(false, true, false);
        OptimizedGraphEngine<float> engine = Engine<float>(configuration);
        OptimizedActivationCache<float> cache = engine
            .Forward(configuration.WorkloadConfiguration!, View<float>([3, 4, 2, -1]), "native")
            .ActivationCache;
        string[] normalization =
        [
            "residual_stream",
            "normalization_scale",
            "mean_square",
            "inverse_root_mean_square",
            "normalized_residual_stream",
        ];
        string[] block = [.. normalization, "up_projection", "gate_projection", "gated_activation"];
        string[] expected =
        [
            "input",
            "output",
            "output_projection.weight",
            "metadata.snapshot_type",
            "metadata.configuration_sha256",
            "metadata.parameter_fingerprint_sha256",
            "metadata.parameter_generation_id",
            "metadata.batch_identity",
            .. normalization.Select(name => "final_normalization." + name),
            .. block.Select(name => "blocks.00000000." + name),
            .. block.Select(name => "blocks.00000001." + name),
        ];

        // When: The native graph exports its complete retained inventory.
        string[] actual =
        [
            .. engine
                .ExportActivationCache(configuration.WorkloadConfiguration!, cache, "native")
                .Select(record => record.Name),
        ];

        // Then: No abbreviated alias or undeclared role can substitute for a canonical emitted name.
        Assert.Equal(expected.Order(StringComparer.Ordinal), actual.Order(StringComparer.Ordinal));
    }

    /// <summary>Both storage routes restore independently with both output heads and losses.</summary>
    [Theory]
    [InlineData(false, false, false, Label = "fp32-projection-mse")]
    [InlineData(false, true, false, Label = "fp32-dense-mse")]
    [InlineData(false, false, true, Label = "fp32-projection-ce")]
    [InlineData(false, true, true, Label = "fp32-dense-ce")]
    [InlineData(true, false, false, Label = "bf16-projection-mse")]
    [InlineData(true, true, false, Label = "bf16-dense-mse")]
    [InlineData(true, false, true, Label = "bf16-projection-ce")]
    [InlineData(true, true, true, Label = "bf16-dense-ce")]
    public void ShouldMatchNativeBackwardWhenCacheIsRestored(bool bf16, bool bias, bool crossEntropy)
    {
        // Given: Nonzero two-block native forward state on the selected route.
        ConfigurationRecord configuration = Configuration(bf16, bias, crossEntropy);

        // When: Its exact typed cache is persisted and restored into a fresh graph owner.
        // Then: Stored dtypes, all backward bytes, immutable replay, and one-use authority agree.
        if (bf16)
        {
            Roundtrip<BFloat16>(configuration);
        }
        else
        {
            Roundtrip<float>(configuration);
        }
    }

    /// <summary>Generation equality remains required even when parameter bytes are identical.</summary>
    [Fact]
    public void ShouldRejectWhenOnlyDestinationGenerationDiffers()
    {
        // Given: Identical immutable parameter contents with a different local generation.
        ConfigurationRecord configuration = Configuration(false, false, false);
        OptimizedGraphEngine<float> producer = Engine<float>(configuration);
        WorkloadConfiguration workload = configuration.WorkloadConfiguration!;
        OptimizedActivationCache<float> cache = producer
            .Forward(workload, View<float>([3, 4, 2, -1]), "native")
            .ActivationCache;
        byte[] bytes = Save(producer, configuration, cache);
        OptimizedGraphEngine<float> consumer = new(
            configuration,
            producer.Parameters.RestoreGeneration(ParameterGenerationId.Parse(new string('a', 64)))
        );

        // When: The new generation attempts to adopt the old native cache.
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

        // Then: Generation binding refuses instead of substituting the matching fingerprint.
        Assert.Equal("Native cache identity differs: metadata.parameter_generation_id.", error.Message);
    }

    private static void Roundtrip<TStorage>(ConfigurationRecord configuration)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedGraphEngine<TStorage> producer = Engine<TStorage>(configuration);
        OptimizedGraphEngine<TStorage> consumer = Engine<TStorage>(configuration);
        WorkloadConfiguration workload = configuration.WorkloadConfiguration!;
        OptimizedActivationCache<TStorage> cache = producer
            .Forward(workload, View<TStorage>([3, 4, 2, -1]), "native")
            .ActivationCache;
        byte[] bytes = Save(producer, configuration, cache);
        TensorViewBinding target =
            workload.LossIdentity == LossIdentity.MeanSquaredError
                ? View<TStorage>([0, 0, 0, 0])
                : ContiguousClassIndex([0, 1], [2]);
        OptimizedGraphBackwardResult<TStorage> expected = producer.Backward(workload, cache, target, "native");
        OptimizedCacheLayout layout = new(configuration, consumer.Parameters, "native", FloatTensor<TStorage>.DataType);
        TensorPackRecord[] inventory = TensorPackCodec.ReadTensorPack(
            bytes,
            TensorPackCodec.HashTensorPack(bytes),
            layout.Budget()
        );
        Assert.All(
            inventory.Where(record =>
                record.Name.EndsWith(".mean_square", StringComparison.Ordinal)
                || record.Name.EndsWith(".inverse_root_mean_square", StringComparison.Ordinal)
            ),
            record => Assert.Equal(ElementDType.Binary32, record.DType)
        );
        using MemoryStream source = new(bytes, writable: false);
        OptimizedActivationCache<TStorage> restored = consumer.RestoreActivationCache(
            workload,
            source,
            (ulong)bytes.Length,
            TensorPackCodec.HashTensorPack(bytes),
            "native"
        );
        Assert.Equal(bytes, Save(consumer, configuration, restored));
        Assert.Throws<KernelException>(() => producer.Backward(workload, restored, target, "native"));
        Assert.Throws<KernelException>(() => consumer.Backward(workload, restored, View<TStorage>([0]), "native"));
        OptimizedGraphBackwardResult<TStorage> actual = consumer.Backward(workload, restored, target, "native");
        Assert.Equal(
            MemoryMarshal.AsBytes(expected.Loss.Values).ToArray(),
            MemoryMarshal.AsBytes(actual.Loss.Values).ToArray()
        );
        Assert.Equal(
            MemoryMarshal.AsBytes(expected.InputGradient.Values).ToArray(),
            MemoryMarshal.AsBytes(actual.InputGradient.Values).ToArray()
        );
        for (int index = 0; index < expected.Gradients.Count; index++)
        {
            Assert.Equal(expected.Gradients[index].Name, actual.Gradients[index].Name);
            Assert.Equal(
                MemoryMarshal.AsBytes(expected.Gradients[index].Tensor.Values).ToArray(),
                MemoryMarshal.AsBytes(actual.Gradients[index].Tensor.Values).ToArray()
            );
        }

        Assert.Throws<KernelException>(() => consumer.Backward(workload, restored, target, "native"));
        source.Position = 0;
        OptimizedActivationCache<TStorage> replay = consumer.RestoreActivationCache(
            workload,
            source,
            (ulong)bytes.Length,
            TensorPackCodec.HashTensorPack(bytes),
            "native"
        );
        Assert.Equal(bytes, Save(consumer, configuration, replay));
        Assert.Equal(
            actual.Loss.Values.ToArray(),
            consumer.Backward(workload, replay, target, "native").Loss.Values.ToArray()
        );
    }

    internal static ConfigurationRecord Configuration(bool bf16, bool bias, bool crossEntropy)
    {
        LossIdentity loss = crossEntropy ? LossIdentity.SoftmaxCrossEntropy : LossIdentity.MeanSquaredError;
        return bf16
            ? BFloat16GraphTestContext.Configuration(loss, bias)
            : CreateConfiguration(loss, bias, batchSize: 2, rmsEpsilon: 0.25, blockCount: 2, intermediateWidth: 2);
    }

    internal static OptimizedGraphEngine<TStorage> Engine<TStorage>(ConfigurationRecord configuration)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return OptimizedGraphTestContext.CreateGraphEngine<TStorage>(configuration, descriptor =>
        {
            float[] values = OptimizedGraphTestContext.ValuesFor(descriptor);
            if (
                descriptor.GraphRole
                is GraphParameterRole.BlockUpProjectionWeight
                    or GraphParameterRole.BlockGateProjectionWeight
                    or GraphParameterRole.BlockDownProjectionWeight
            )
            {
                Array.Fill(values, 0.125F);
            }
            return values;
        });
    }

    internal static TensorViewBinding View<TStorage>(float[] values)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        TStorage[] stored = Array.ConvertAll(values, static value => TStorage.CreateChecked(value));
        return TensorViewBinding.Create(FloatTensor<TStorage>.Create(stored, new(values.Length == 4 ? [2, 2] : [1])));
    }

    internal static byte[] Save<TStorage>(
        OptimizedGraphEngine<TStorage> engine,
        ConfigurationRecord configuration,
        OptimizedActivationCache<TStorage> cache
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedCacheLayout layout = new(configuration, engine.Parameters, "native", FloatTensor<TStorage>.DataType);
        using RunnerTensorPackStage stage = new();
        TensorPackCodec.WriteTensorPack(
            stage,
            engine.ExportActivationCache(configuration.WorkloadConfiguration!, cache, "native"),
            layout.Budget()
        );
        using Stream source = stage.OpenStagedSource();
        using MemoryStream destination = new();
        source.CopyTo(destination);
        return destination.ToArray();
    }
}
