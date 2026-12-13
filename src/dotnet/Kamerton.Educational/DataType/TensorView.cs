using System;
using Kamerton.Contracts.Semantics;

namespace Kamerton.Educational.DataType;

/// <summary>An immutable, stride-aware educational tensor with bounded read-only storage access.</summary>
/// <remarks>Public factories capture caller buffers; graph results retain their original storage.</remarks>
public sealed partial class TensorView
{
    private readonly Array storage;

    private TensorView(Array storage, TensorViewDescriptor descriptor)
    {
        this.storage = storage;
        Descriptor = descriptor;
    }

    internal ReadOnlySpan<byte> AxisOrder => Descriptor.AxisOrder;

    /// <summary>Gets the complete immutable LAYOUT-001 descriptor, including strides and offset.</summary>
    public TensorViewDescriptor Descriptor { get; }

    /// <summary>Gets the exact physical storage dtype; BF16 results are not widened.</summary>
    public ElementDType ElementDType => Descriptor.ElementDType;

    /// <summary>Gets the logical tensor shape.</summary>
    public TensorShape Shape => Descriptor.Shape;

    internal ulong StorageExtentElements => Descriptor.StorageExtentElements;

    internal StorageIdentity StorageIdentity => Descriptor.StorageIdentity;

    internal ulong StorageOffsetElements => Descriptor.StorageOffsetElements;

    internal ReadOnlySpan<ulong> StridesElements => Descriptor.StridesElements;

    internal NormalizedLayoutTransform Transform => Descriptor.Transform;

    internal TensorViewClass ViewClass => Descriptor.ViewClass;

    /// <summary>Reads the retained storage in its exact CLR dtype; use the descriptor for strided views.</summary>
    /// <typeparam name="TElement">Exact storage type, such as float, BFloat16, or uint.</typeparam>
    /// <returns>A read-only view of the complete retained allocation.</returns>
    public ReadOnlySpan<TElement> GetReadOnlyStorage<TElement>()
        where TElement : unmanaged
    {
        return GetStorageArray<TElement>();
    }

    internal TElement[] GetStorageArray<TElement>()
        where TElement : unmanaged
    {
        return storage.GetType() == typeof(TElement[])
            ? (TElement[])storage
            : throw new DataTypeException("Requested CLR element type must exactly match the admitted storage type.");
    }

    internal int GetStorageIndex(ReadOnlySpan<ulong> indices)
    {
        if (indices.Length != Shape.Rank)
        {
            throw new DataTypeException("Tensor index rank must equal TensorShape rank.");
        }

        try
        {
            ulong address = StorageOffsetElements;
            for (int axis = 0; axis < indices.Length; axis++)
            {
                ulong index = indices[axis];
                if (index >= Shape[axis])
                {
                    throw new DataTypeException("Tensor index is outside its logical dimension.");
                }

                address = checked(address + checked(index * StridesElements[axis]));
            }

            return checked((int)address);
        }
        catch (OverflowException error)
        {
            throw new DataTypeException("Tensor address overflows checked arithmetic.", error);
        }
    }

    /// <summary>Reads one logical element using the validated strides and storage offset.</summary>
    /// <typeparam name="TElement">Exact CLR storage type.</typeparam>
    /// <param name="indices">One in-bounds index per logical dimension.</param>
    public TElement ReadValue<TElement>(ReadOnlySpan<ulong> indices)
        where TElement : unmanaged
    {
        ReadOnlySpan<TElement> typedStorage = GetReadOnlyStorage<TElement>();
        return typedStorage[GetStorageIndex(indices)];
    }

    /// <summary>Copies an admitted rank-one or rank-two binary32 view into the caller's row-major buffer.</summary>
    internal void CopyLogicalBinary32To(Span<float> destination)
    {
        Span<ulong> indices = stackalloc ulong[2];
        int destinationIndex = 0;
        if (Shape.Rank == 1)
        {
            for (ulong elementIndex = 0; elementIndex < Shape[0]; elementIndex++)
            {
                indices[0] = elementIndex;
                destination[destinationIndex++] = ReadValue<float>(indices[..1]);
            }

            return;
        }

        for (ulong row = 0; row < Shape[0]; row++)
        {
            indices[0] = row;
            for (ulong column = 0; column < Shape[1]; column++)
            {
                indices[1] = column;
                destination[destinationIndex++] = ReadValue<float>(indices);
            }
        }
    }
}
