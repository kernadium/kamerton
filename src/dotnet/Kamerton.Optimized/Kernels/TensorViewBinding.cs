using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels.Kernel;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Kernels;

/// <summary>Binds one shared descriptor to engine-owned storage without copying.</summary>
public sealed class TensorViewBinding
{
    private readonly object storage;

    private TensorViewBinding(object storage, TensorViewDescriptor descriptor)
    {
        this.storage = storage;
        Descriptor = descriptor;
    }

    /// <summary>Gets the immutable, allocation-bound shape, dtype, stride and offset descriptor.</summary>
    public TensorViewDescriptor Descriptor { get; }

    /// <summary>Binds an immutable allocation without copying or materializing its view.</summary>
    /// <param name="storage">Allocation retained for the lifetime of the binding.</param>
    /// <param name="descriptor">Descriptor identifying this allocation and its exact CLR dtype.</param>
    public static TensorViewBinding Create<TStorage>(
        OwnedTensorStorage<TStorage> storage,
        TensorViewDescriptor descriptor
    )
        where TStorage : unmanaged
    {
        ArgumentNullException.ThrowIfNull(storage);
        ArgumentNullException.ThrowIfNull(descriptor);
        if (descriptor.StorageExtentElements != storage.Extent || descriptor.StorageIdentity != storage.Identity)
        {
            throw new KernelException(
                KernelException.ShapeMismatch,
                "View descriptor must identify the exact bound engine allocation."
            );
        }

        if (ElementDTypeContract.GetStorageElementType(descriptor.ElementDType) != typeof(TStorage))
        {
            throw new KernelException(
                KernelException.UnsupportedViewOrDType,
                "View dtype must exactly match its bound CLR storage type."
            );
        }

        return new TensorViewBinding(storage, descriptor);
    }

    /// <summary>Binds a contiguous floating-point tensor without copying its values.</summary>
    /// <param name="tensor">Immutable fp32 or bf16 tensor to retain.</param>
    public static TensorViewBinding Create<TStorage>(FloatTensor<TStorage> tensor)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ArgumentNullException.ThrowIfNull(tensor);
        TensorViewDescriptor descriptor = TensorViewDescriptor.CreateContiguous(
            tensor.Shape,
            tensor.Shape.ElementCount,
            tensor.StorageIdentity,
            FloatTensor<TStorage>.DataType
        );
        return new TensorViewBinding(tensor, descriptor);
    }

    internal TensorViewBinding TransposeRankTwo()
    {
        RequireTransposeRankTwo();

        TensorShape transposedShape = new([Descriptor.Shape[1], Descriptor.Shape[0]]);
        ReadOnlySpan<byte> transposedAxisOrder =
            Descriptor.StridesElements[1] >= Descriptor.StridesElements[0] ? [0, 1] : [1, 0];
        TensorViewDescriptor transposedDescriptor = new(
            transposedShape,
            [Descriptor.StridesElements[1], Descriptor.StridesElements[0]],
            Descriptor.StorageOffsetElements,
            Descriptor.StorageExtentElements,
            Descriptor.StorageIdentity,
            transposedAxisOrder,
            new NormalizedLayoutTransform([1, 0], [1, 1]),
            Descriptor.ElementDType
        );
        return new TensorViewBinding(storage, transposedDescriptor);
    }

    internal void RequireTransposeRankTwo()
    {
        if (Descriptor.Shape.Rank != 2 || Descriptor.ViewClass != TensorViewClass.ContiguousZeroOffsetRowMajor)
        {
            throw new KernelException(
                KernelException.UnsupportedViewOrDType,
                "Direct transpose requires one contiguous rank-two allocation."
            );
        }
    }

    internal FloatTensor BindDirectBinary32(string role)
    {
        return BindDirect<float>(role);
    }

    internal FloatTensor<TStorage> BindDirect<TStorage>(string role)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        if (
            Descriptor.ElementDType != FloatTensor<TStorage>.DataType
            || (storage is not OwnedTensorStorage<TStorage> && storage is not FloatTensor<TStorage>)
        )
        {
            throw new KernelException(
                KernelException.UnsupportedViewOrDType,
                $"{role} must use the resolved {FloatTensor<TStorage>.DataType} storage route."
            );
        }

        if (Descriptor.ViewClass != TensorViewClass.ContiguousZeroOffsetRowMajor)
        {
            throw new KernelException(
                KernelException.UnsupportedViewOrDType,
                $"{role} requires an explicit reported materialization that this request forbids."
            );
        }
        if (storage is FloatTensor<TStorage> tensor)
        {
            return tensor;
        }

        OwnedTensorStorage<TStorage> typedStorage = (OwnedTensorStorage<TStorage>)storage;
        return FloatTensor<TStorage>.BorrowOwnedStorage(
            typedStorage.BorrowArray(),
            Descriptor.Shape,
            Descriptor.StorageIdentity,
            role
        );
    }

    internal UInt32Tensor BindDirectUnsigned32(string role)
    {
        if (
            Descriptor.ElementDType != ElementDType.Unsigned32
            || storage is not OwnedTensorStorage<uint> unsigned32Storage
        )
        {
            throw new KernelException(KernelException.UnsupportedViewOrDType, $"{role} must use exact uint32 storage.");
        }

        if (Descriptor.ViewClass != TensorViewClass.ContiguousZeroOffsetRowMajor)
        {
            throw new KernelException(
                KernelException.UnsupportedViewOrDType,
                $"{role} requires an explicit reported materialization that this request forbids."
            );
        }
        return UInt32Tensor.BorrowOwnedStorage(
            unsigned32Storage.BorrowArray(),
            Descriptor.Shape,
            Descriptor.StorageIdentity,
            role
        );
    }
}
