using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels.Kernel;

namespace Kamerton.Optimized.Kernels;

/// <summary>Contiguous floating-point storage whose element type is fixed for each CPU route.</summary>
public sealed class FloatTensor<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private readonly TStorage[] storage;
    private readonly int elementCount;

    /// <summary>Captures caller values into an independently owned fp32 or bf16 tensor.</summary>
    /// <param name="values">Contiguous values in exactly the declared storage dtype.</param>
    /// <param name="shape">Shape whose element count must equal the supplied value count.</param>
    public FloatTensor(ReadOnlySpan<TStorage> values, TensorShape shape)
    {
        ArgumentNullException.ThrowIfNull(shape);
        _ = DataType;
        elementCount = RequireSupportedExtent(shape, "Tensor");
        if (values.Length != elementCount)
        {
            throw new KernelException(
                KernelException.ShapeMismatch,
                "Tensor storage length must equal its shape element count."
            );
        }
        storage = values.ToArray();
        Shape = shape;
        StorageIdentity = StorageIdentity.ForOwner(storage);
    }

    private FloatTensor(TStorage[] storage, TensorShape shape, StorageIdentity storageIdentity)
    {
        _ = DataType;
        this.storage = storage;
        Shape = shape;
        elementCount = RequireSupportedExtent(shape, "Tensor");
        StorageIdentity = storageIdentity;
    }

    /// <summary>Gets the immutable contiguous tensor shape.</summary>
    public TensorShape Shape { get; }

    // Inlined so the type test folds to a constant in the optimized kernels that check it.
    internal static ElementDType DataType
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get =>
            typeof(TStorage) == typeof(float) ? ElementDType.Binary32
            : typeof(TStorage) == typeof(BFloat16) ? ElementDType.BFloat16
            : throw new KernelException(
                KernelException.UnsupportedViewOrDType,
                "Optimized floating-point storage supports only fp32 and bf16."
            );
    }

    internal StorageIdentity StorageIdentity { get; }

    /// <summary>Gets a bounded read-only view; the tensor retains ownership of its storage.</summary>
    public ReadOnlySpan<TStorage> Values => storage.AsSpan(0, elementCount);

    // Keep the logical extent bounded even when lifecycle storage has spare capacity.
    internal ReadOnlyMemory<TStorage> BorrowMemory()
    {
        return storage.AsMemory(0, elementCount);
    }

    internal static FloatTensor<TStorage> Create(ReadOnlySpan<TStorage> values, TensorShape shape)
    {
        return new FloatTensor<TStorage>(values, shape);
    }

    internal static FloatTensor<TStorage> Scalar(TStorage value)
    {
        TStorage[] storage = [value];
        return new FloatTensor<TStorage>(storage, new TensorShape([]), StorageIdentity.ForOwner(storage));
    }

    internal static FloatTensor<TStorage> TakeOwnership(TStorage[] values, TensorShape shape, string role)
    {
        RequireOwnedLength(values, shape, role);
        KernelGuard.RequireFinite<TStorage>(values, role);
        return new FloatTensor<TStorage>(values, shape, StorageIdentity.ForOwner(values));
    }

    /// <summary>Takes ownership of a caller-private buffer whose elements already passed finite validation.</summary>
    internal static FloatTensor<TStorage> TakeValidatedOwnership(TStorage[] values, TensorShape shape, string role)
    {
        RequireOwnedLength(values, shape, role);
        return new FloatTensor<TStorage>(values, shape, StorageIdentity.ForOwner(values));
    }

    private static void RequireOwnedLength(TStorage[] values, TensorShape shape, string role)
    {
        ArgumentNullException.ThrowIfNull(values);
        ArgumentNullException.ThrowIfNull(shape);
        if (values.Length != RequireSupportedExtent(shape, role))
        {
            throw new KernelException(
                KernelException.ShapeMismatch,
                $"{role} storage length must equal its shape element count."
            );
        }
    }

    internal static FloatTensor<TStorage> BorrowOwnedStorage(
        TStorage[] values,
        TensorShape shape,
        StorageIdentity storageIdentity,
        string role
    )
    {
        ArgumentNullException.ThrowIfNull(values);
        ArgumentNullException.ThrowIfNull(shape);
        if (values.Length < RequireSupportedExtent(shape, role))
        {
            throw new KernelException(
                KernelException.ShapeMismatch,
                $"{role} storage length must cover its shape element count."
            );
        }

        if (StorageIdentity.ForOwner(values) != storageIdentity)
        {
            throw new KernelException(
                KernelException.ShapeMismatch,
                $"{role} storage identity does not match its engine-owned allocation."
            );
        }

        return new FloatTensor<TStorage>(values, shape, storageIdentity);
    }

    internal static TStorage[] Allocate(TensorShape shape, string role)
    {
        try
        {
            return new TStorage[RequireSupportedExtent(shape, role)];
        }
        catch (OutOfMemoryException error)
        {
            throw new KernelException(
                KernelException.ExtentOverflow,
                $"{role} cannot be allocated by this implementation.",
                error
            );
        }
    }

    /// <summary>Allocates contiguous storage without zero-initialization when the caller fills every element.</summary>
    internal static TStorage[] AllocateUninitialized(TensorShape shape, string role)
    {
        try
        {
            return GC.AllocateUninitializedArray<TStorage>(RequireSupportedExtent(shape, role));
        }
        catch (OutOfMemoryException error)
        {
            throw new KernelException(
                KernelException.ExtentOverflow,
                $"{role} cannot be allocated by this implementation.",
                error
            );
        }
    }

    private static int RequireSupportedExtent(TensorShape shape, string role)
    {
        try
        {
            return checked((int)shape.ElementCount);
        }
        catch (OverflowException error)
        {
            throw new KernelException(
                KernelException.ExtentOverflow,
                $"{role} element count exceeds this implementation's contiguous extent.",
                error
            );
        }
    }
}
