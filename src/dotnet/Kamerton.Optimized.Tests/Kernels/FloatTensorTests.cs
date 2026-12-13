using System;
using System.Numerics;
using System.Runtime.InteropServices;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Xunit;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Verifies native-width owned storage for the dotnet_optimized floating-point routes.</summary>
public sealed class FloatTensorTests
{
    /// <summary>Verifies bf16 binding retains actual two-byte elements and allocation identity.</summary>
    [Fact]
    public void ShouldKeepNativeStorageWhenBFloat16TensorIsBound()
    {
        // Given: Native bf16 storage containing a finite subnormal and signed zero.
        BFloat16[] values = [BitConverter.UInt16BitsToBFloat16(0x0001), BitConverter.UInt16BitsToBFloat16(0x8000)];
        FloatTensor<BFloat16> tensor = FloatTensor<BFloat16>.Create(values, new TensorShape([2]));

        // When: The direct bf16 route binds the tensor without materializing a wider copy.
        TensorViewBinding binding = TensorViewBinding.Create(tensor);
        FloatTensor<BFloat16> bound = binding.BindDirect<BFloat16>("Input");
        values[0] = BitConverter.UInt16BitsToBFloat16(0x3F80);

        // Then: The original independent two-byte payload and identity are retained.
        Assert.Same(tensor, bound);
        Assert.Equal(ElementDType.BFloat16, binding.Descriptor.ElementDType);
        Assert.Equal(tensor.StorageIdentity, binding.Descriptor.StorageIdentity);
        Assert.Equal(4, MemoryMarshal.AsBytes(bound.Values).Length);
        Assert.Equal((ushort)0x0001, BitConverter.BFloat16ToUInt16Bits(bound.Values[0]));
        Assert.Equal((ushort)0x8000, BitConverter.BFloat16ToUInt16Bits(bound.Values[1]));
    }

    /// <summary>Verifies selecting fp32 cannot silently widen a bf16 allocation.</summary>
    [Fact]
    public void ShouldRejectWhenBFloat16StorageIsBoundAsBinary32()
    {
        // Given: A tensor whose payload and descriptor both specify bf16.
        FloatTensor<BFloat16> tensor = FloatTensor<BFloat16>.Create(
            [BitConverter.UInt16BitsToBFloat16(0x3F80)],
            new TensorShape([1])
        );
        TensorViewBinding binding = TensorViewBinding.Create(tensor);

        // When: A caller requests the incompatible fp32 route.
        KernelException error = Assert.Throws<KernelException>(() => binding.BindDirectBinary32("Input"));

        // Then: No conversion or substituted tensor is admitted.
        Assert.Equal(KernelException.UnsupportedViewOrDType, error.Code);
    }

    /// <summary>Verifies admitted caller storage cannot mutate a tensor after construction.</summary>
    [Fact]
    public void ShouldOwnIndependentStorageWhenTensorIsCreated()
    {
        // Given: Mutable caller storage for a rank-one tensor.
        float[] callerStorage = [1.0F, 2.0F, 3.0F];

        // When: A tensor is created and the caller mutates its original array.
        FloatTensor tensor = FloatTensor.Create(callerStorage, new TensorShape([3]));
        callerStorage[0] = 99.0F;

        // Then: The admitted tensor retains its original independent values.
        Assert.Equal([1.0F, 2.0F, 3.0F], tensor.Values.ToArray());
        Assert.NotSame(callerStorage, tensor.StorageIdentity);
    }

    /// <summary>Verifies storage extent is checked against the complete logical shape.</summary>
    [Fact]
    public void ShouldRejectWhenStorageLengthDiffersFromShape()
    {
        // Given: Two values paired with a three-element shape.
        TensorShape shape = new([3]);

        // When: Tensor admission validates the storage extent.
        KernelException error = Assert.Throws<KernelException>(() => FloatTensor.Create([1.0F, 2.0F], shape));

        // Then: A stable shape refusal is returned.
        Assert.Equal(KernelException.ShapeMismatch, error.Code);
    }
}
