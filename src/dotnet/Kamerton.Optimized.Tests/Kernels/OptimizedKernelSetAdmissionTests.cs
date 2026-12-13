using System;
using System.Linq;
using System.Numerics;
using System.Reflection;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.KernelSet;
using Kamerton.Optimized.Kernels.Simd;
using Xunit;
using static Kamerton.Optimized.Tests.Kernels.OptimizedKernelTestContext;
using DenseForwardCache = Kamerton.Optimized.Kernels.KernelSet.DenseForwardCache<float>;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;
using MeanSquaredErrorForwardCache = Kamerton.Optimized.Kernels.KernelSet.MeanSquaredErrorForwardCache<float>;
using OptimizedKernelSet = Kamerton.Optimized.Kernels.KernelSet.OptimizedKernelSet<float>;
using RmsNormForwardCache = Kamerton.Optimized.Kernels.KernelSet.RmsNormForwardCache<float>;
using SiluForwardCache = Kamerton.Optimized.Kernels.KernelSet.SiluForwardCache<float>;
using SwiGluForwardCache = Kamerton.Optimized.Kernels.KernelSet.SwiGluForwardCache<float>;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Verifies dotnet_optimized cache authority and strict view/dtype admission.</summary>
public sealed class OptimizedKernelSetAdmissionTests
{
    /// <summary>Verifies cache construction and owner authority remain assembly-private.</summary>
    [Fact]
    public void ShouldHideCacheConstructionWhenAuthorityAndMissingCacheAreInspected()
    {
        // Given: Every public cache abstraction and one concrete optimized kernel set.
        Type[] handles =
        [
            typeof(SiluForwardCache),
            typeof(SwiGluForwardCache),
            typeof(MeanSquaredErrorForwardCache),
            typeof(DenseForwardCache),
            typeof(RmsNormForwardCache),
            typeof(SoftmaxCrossEntropyForwardCache),
        ];
        Assert.All(handles, handle =>
        {
            Assert.True(handle.IsAbstract);
            Assert.Null(
                handle.GetProperty(
                    "OwnerIdentity",
                    BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic
                )
            );
            Assert.All(handle.GetConstructors(BindingFlags.Instance | BindingFlags.NonPublic), constructor =>
                Assert.True(constructor.IsFamilyAndAssembly)
            );
        });
        OptimizedKernelSet kernels = CreateKernelSet();
        SiluForwardCache actual = kernels.SiluForward(ContiguousView([1.0F], [1]), Scope()).Cache;

        // When: Reflection inspects construction and backward receives no cache authority.
        Assert.True(actual.GetType().IsNestedPrivate);
        KernelException error = Assert.Throws<KernelException>(() =>
            kernels.SiluBackward(null!, ContiguousView([1.0F], [1]), Scope())
        );

        // Then: Concrete cache construction stays private and the refusal is canonical.
        Assert.Equal(KernelException.StaleOrMissingCache, error.Code);
    }

    /// <summary>Verifies actual vector width and MSE horizontal order are reported.</summary>
    [Fact]
    public void ShouldReportResolvedReductionRouteWhenMseForwardRuns()
    {
        // Given: One configured route whose actual ISA width is resolved at runtime.
        OptimizedKernelSet kernels = CreateKernelSet();
        KernelExecutionScope scope = Scope();
        int width = SimdExecution.LaneCount;
        float[] prediction = [.. Enumerable.Repeat(2.0F, width + 1)];
        float[] target = [.. Enumerable.Repeat(1.0F, width + 1)];

        // When: MSE forward executes a vector body and scalar tail.
        KernelForwardExecution<FloatTensor, MeanSquaredErrorForwardCache> result = kernels.MeanSquaredErrorForward(
            ContiguousView(prediction, [checked((ulong)prediction.Length)]),
            ContiguousView(target, [checked((ulong)target.Length)]),
            scope
        );

        // Then: Same-computation evidence identifies lane count and exact horizontal route.
        Assert.Equal(width, result.Receipt.Route.LaneCount);
        Assert.Equal(
            $"vector_{width}_lane_accumulators_then_ascending_lane_sum_then_scalar_tail",
            result.Receipt.Route.MseReductionRouteIdentity
        );
        Assert.Contains($"fp32_{width}", result.Receipt.Route.ResolvedRouteIdentity, StringComparison.Ordinal);
    }

    /// <summary>Verifies direct operation binding borrows rather than clones engine storage.</summary>
    [Fact]
    public void ShouldRetainStorageIdentityWhenDirectSiluForwardBindsInput()
    {
        // Given: One engine-owned allocation and its shared canonical descriptor.
        float[] values = [0.0F, 1.0F];
        OwnedTensorStorage<float> storage = OwnedTensorStorage<float>.TakeOwnership(values);
        TensorViewDescriptor descriptor = TensorViewDescriptor.CreateContiguous(
            new TensorShape([2]),
            storage.Extent,
            storage.Identity,
            ElementDType.Binary32
        );
        TensorViewBinding binding = TensorViewBinding.Create(storage, descriptor);

        // When: SiLU forward binds the direct view and retains its exact cache input.
        KernelForwardExecution<FloatTensor, SiluForwardCache> result = CreateKernelSet().SiluForward(binding, Scope());

        // Then: Input and cache keep the allocation identity while output is fresh.
        Assert.Equal(storage.Identity, result.Cache.GateProjection.StorageIdentity);
        Assert.NotEqual(storage.Identity, result.Value.StorageIdentity);
        Assert.Equal(0, result.Receipt.MaterializationRecordCount);
        Assert.Equal("direct_execution", result.Receipt.ExecutionDisposition);
    }

    /// <summary>Verifies a backward cache cannot cross engine instances.</summary>
    [Fact]
    public void ShouldRejectWhenSwiGluCacheBelongsToAnotherEngine()
    {
        // Given: A cache created by one dotnet_optimized kernel-set instance.
        OptimizedKernelSet first = CreateKernelSet();
        OptimizedKernelSet second = CreateKernelSet();
        KernelExecutionScope scope = Scope();
        SwiGluForwardCache cache = first
            .SwiGluForward(ContiguousView([1.0F], [1, 1]), ContiguousView([2.0F], [1, 1]), scope)
            .Cache;

        // When: A different engine instance attempts to consume it.
        KernelException error = Assert.Throws<KernelException>(() =>
            second.SwiGluBackward(cache, ContiguousView([1.0F], [1, 1]), scope)
        );

        // Then: Engine-owned cache provenance fails closed.
        Assert.Equal(KernelException.StaleOrMissingCache, error.Code);
    }

    /// <summary>Verifies a cache is bound to the exact batch and parameter generation.</summary>
    [Fact]
    public void ShouldRejectWhenMseCacheScopeDiffersFromBackwardScope()
    {
        // Given: An MSE cache bound to batch one at generation seven.
        OptimizedKernelSet kernels = CreateKernelSet();
        MeanSquaredErrorForwardCache cache = kernels
            .MeanSquaredErrorForward(ContiguousView([1.0F], [1]), ContiguousView([0.0F], [1]), Scope())
            .Cache;

        // When: Backward presents a different parameter-generation identity.
        KernelException error = Assert.Throws<KernelException>(() =>
            kernels.MeanSquaredErrorBackward(
                cache,
                ContiguousView([1.0F], []),
                Scope(parameterGenerationIdentity: "0000000000000000000000000000000000000000000000000000000000000008")
            )
        );

        // Then: No gradient is computed from stale forward state.
        Assert.Equal(KernelException.StaleOrMissingCache, error.Code);
    }

    /// <summary>Verifies noncanonical layout refuses when materialization is forbidden.</summary>
    [Fact]
    public void ShouldRefuseTypedLayoutWhenRequestForbidsRequiredMaterialization()
    {
        // Given: A valid positive-stride noncontiguous source view.
        OptimizedKernelSet kernels = CreateKernelSet();
        OwnedTensorStorage<float> storage = OwnedTensorStorage<float>.TakeOwnership([1.0F, 2.0F, 99.0F, 3.0F, 4.0F]);
        TensorViewDescriptor descriptor = new(
            new TensorShape([2, 2]),
            [3, 1],
            0,
            storage.Extent,
            storage.Identity,
            [0, 1],
            new NormalizedLayoutTransform([0, 1], [1, 1]),
            ElementDType.Binary32
        );
        TensorViewBinding strided = TensorViewBinding.Create(storage, descriptor);

        // When: The current forbid-materialization route binds the view.
        KernelException error = Assert.Throws<KernelException>(() =>
            kernels.ConvertDType(strided, ElementDType.Binary32, Scope())
        );

        // Then: The descriptor is valid and classified, but no hidden packing occurs.
        Assert.Equal(TensorViewClass.StridedNoncontiguous, strided.Descriptor.ViewClass);
        Assert.Equal(KernelException.UnsupportedViewOrDType, error.Code);
    }

    /// <summary>Verifies source and destination dtype identities both participate in dispatch.</summary>
    [Fact]
    public void ShouldRejectWhenDTypeConversionDestinationIsUnsupported()
    {
        // Given: A valid direct fp32 source and an unsupported bf16 destination request.
        OptimizedKernelSet kernels = CreateKernelSet();
        TensorViewBinding source = ContiguousView([1.0F], [1]);

        // When: The explicit conversion route validates both dtype identities.
        KernelException error = Assert.Throws<KernelException>(() =>
            kernels.ConvertDType(source, ElementDType.BFloat16, Scope())
        );

        // Then: Silent dtype substitution is refused.
        Assert.Equal(KernelException.UnsupportedViewOrDType, error.Code);
    }

    /// <summary>Verifies declared dtype must agree with concrete storage representation.</summary>
    [Fact]
    public void ShouldRejectWhenTensorStorageContradictsDeclaredDType()
    {
        // Given: Binary32 storage mislabeled as bf16.
        OwnedTensorStorage<float> storage = OwnedTensorStorage<float>.TakeOwnership([1.0F]);
        TensorViewDescriptor descriptor = TensorViewDescriptor.CreateContiguous(
            new TensorShape([1]),
            storage.Extent,
            storage.Identity,
            ElementDType.BFloat16
        );

        // When: The complete tensor descriptor is admitted.
        KernelException error = Assert.Throws<KernelException>(() => TensorViewBinding.Create(storage, descriptor));

        // Then: Representation and dtype identity fail closed.
        Assert.Equal(KernelException.UnsupportedViewOrDType, error.Code);
    }

    /// <summary>Verifies a correctly typed non-fp32 source is refused by the current route.</summary>
    [Fact]
    public void ShouldRejectWhenDTypeConversionSourceRouteIsUnsupported()
    {
        // Given: A valid contiguous bf16 source descriptor.
        BFloat16 one = BitConverter.UInt16BitsToBFloat16(0x3F80);
        OwnedTensorStorage<BFloat16> storage = OwnedTensorStorage<BFloat16>.TakeOwnership([one]);
        TensorViewDescriptor descriptor = TensorViewDescriptor.CreateContiguous(
            new TensorShape([1]),
            storage.Extent,
            storage.Identity,
            ElementDType.BFloat16
        );
        TensorViewBinding source = TensorViewBinding.Create(storage, descriptor);

        // When: The fp32-only optimized conversion route binds the source.
        KernelException error = Assert.Throws<KernelException>(() =>
            CreateKernelSet().ConvertDType(source, ElementDType.Binary32, Scope())
        );

        // Then: The explicit source-route refusal is stable.
        Assert.Equal(KernelException.UnsupportedViewOrDType, error.Code);
    }
}
