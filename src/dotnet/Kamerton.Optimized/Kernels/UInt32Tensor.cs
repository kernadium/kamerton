using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels.Kernel;

namespace Kamerton.Optimized.Kernels;

/// <summary>Borrowed contiguous uint32 tensor used for exact class-index inputs.</summary>
internal sealed class UInt32Tensor
{
    private readonly uint[] storage;
    private readonly int elementCount;

    private UInt32Tensor(uint[] storage, TensorShape shape, StorageIdentity storageIdentity)
    {
        this.storage = storage;
        Shape = shape;
        elementCount = checked((int)shape.ElementCount);
        StorageIdentity = storageIdentity;
    }

    internal TensorShape Shape { get; }

    internal StorageIdentity StorageIdentity { get; }

    internal ReadOnlySpan<uint> Values => storage.AsSpan(0, elementCount);

    internal ReadOnlyMemory<uint> BorrowMemory() => storage.AsMemory(0, elementCount);

    internal static UInt32Tensor BorrowOwnedStorage(
        uint[] values,
        TensorShape shape,
        StorageIdentity storageIdentity,
        string role
    )
    {
        ArgumentNullException.ThrowIfNull(values);
        ArgumentNullException.ThrowIfNull(shape);
        int elementCount;
        try
        {
            elementCount = checked((int)shape.ElementCount);
        }
        catch (OverflowException error)
        {
            throw new KernelException(
                KernelException.ExtentOverflow,
                $"{role} element count exceeds this implementation's contiguous extent.",
                error
            );
        }

        if (values.Length < elementCount || StorageIdentity.ForOwner(values) != storageIdentity)
        {
            throw new KernelException(
                KernelException.ShapeMismatch,
                $"{role} storage does not match its engine-owned allocation and shape."
            );
        }

        return new UInt32Tensor(values, shape, storageIdentity);
    }
}
