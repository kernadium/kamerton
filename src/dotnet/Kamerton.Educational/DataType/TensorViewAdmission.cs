using System;
using Kamerton.Contracts.Semantics;

namespace Kamerton.Educational.DataType;

/// <summary>Binds the shared LAYOUT-001 descriptor to one exact educational-engine array.</summary>
public sealed partial class TensorView
{
    /// <summary>Captures caller values once as independently owned contiguous storage, without conversion.</summary>
    /// <typeparam name="TElement">Exact CLR storage type for elementDType.</typeparam>
    /// <param name="values">Complete source allocation, copied before publication.</param>
    /// <param name="shape">Logical tensor shape.</param>
    /// <param name="elementDType">Exact dtype; graph admission separately enforces its supported inputs.</param>
    public static TensorView CopyFrom<TElement>(
        ReadOnlySpan<TElement> values,
        TensorShape shape,
        ElementDType elementDType
    )
        where TElement : unmanaged
    {
        return AdmitContiguous(values.ToArray(), shape, elementDType);
    }

    /// <summary>Creates a read-only view over this allocation without converting or copying values.</summary>
    /// <param name="descriptor">Validated layout bound to this exact storage identity, extent, and dtype.</param>
    /// <returns>A view whose operator-specific layout admission remains unchanged.</returns>
    public TensorView CreateView(TensorViewDescriptor descriptor)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        return
            descriptor.StorageIdentity != StorageIdentity
            || descriptor.StorageExtentElements != StorageExtentElements
            || descriptor.ElementDType != ElementDType
            ? throw new DataTypeException("A view must retain its exact owning storage identity, extent, and dtype.")
            : new TensorView(storage, descriptor);
    }

    internal static TensorView Admit<TElement>(
        TElement[] storage,
        TensorShape shape,
        ReadOnlySpan<ulong> stridesElements,
        ulong storageOffsetElements,
        ulong storageExtentElements,
        ReadOnlySpan<byte> axisOrder,
        NormalizedLayoutTransform transform,
        ElementDType elementDType
    )
        where TElement : unmanaged
    {
        TElement[] exactStorage = RequireStorage(storage, storageExtentElements, elementDType);
        ArgumentNullException.ThrowIfNull(shape);
        ArgumentNullException.ThrowIfNull(transform);
        try
        {
            TensorViewDescriptor descriptor = new(
                shape,
                stridesElements,
                storageOffsetElements,
                storageExtentElements,
                StorageIdentity.ForOwner(exactStorage),
                axisOrder,
                transform,
                elementDType
            );
            return new TensorView(exactStorage, descriptor);
        }
        catch (TensorViewDescriptorException error)
        {
            throw new DataTypeException(error.Message, error.InnerException ?? error);
        }
        catch (ArgumentException error)
        {
            throw new DataTypeException(error.Message, error);
        }
        catch (OverflowException error)
        {
            throw new DataTypeException("Tensor view descriptor overflows checked LAYOUT-001 arithmetic.", error);
        }
    }

    internal static TensorView AdmitContiguous<TElement>(
        TElement[] storage,
        TensorShape shape,
        ElementDType elementDType
    )
        where TElement : unmanaged
    {
        ArgumentNullException.ThrowIfNull(shape);
        ulong storageExtentElements = storage is null ? 0 : checked((ulong)storage.LongLength);
        TElement[] exactStorage = RequireStorage(storage, storageExtentElements, elementDType);
        try
        {
            TensorViewDescriptor descriptor = TensorViewDescriptor.CreateContiguous(
                shape,
                storageExtentElements,
                StorageIdentity.ForOwner(exactStorage),
                elementDType
            );
            return new TensorView(exactStorage, descriptor);
        }
        catch (TensorViewDescriptorException error)
        {
            throw new DataTypeException(error.Message, error.InnerException ?? error);
        }
        catch (ArgumentException error)
        {
            throw new DataTypeException(error.Message, error);
        }
        catch (OverflowException error)
        {
            throw new DataTypeException(
                "Contiguous tensor view descriptor overflows checked LAYOUT-001 arithmetic.",
                error
            );
        }
    }

    private static TElement[] RequireStorage<TElement>(
        TElement[]? storage,
        ulong storageExtentElements,
        ElementDType elementDType
    )
        where TElement : unmanaged
    {
        if (storage is null)
        {
            throw new DataTypeException("Storage must be an exact typed array allocation.");
        }

        Type expectedStorageElementType;
        try
        {
            expectedStorageElementType = ElementDTypeContract.GetStorageElementType(elementDType);
        }
        catch (ArgumentOutOfRangeException error)
        {
            throw new DataTypeException("Element dtype is outside the closed identity set.", error);
        }

        if (typeof(TElement) != expectedStorageElementType || storage.GetType() != typeof(TElement[]))
        {
            throw new DataTypeException("Element dtype must exactly match the CLR storage element type.");
        }

        ulong allocationExtent = checked((ulong)storage.LongLength);
        return storageExtentElements > 0 && storageExtentElements == allocationExtent
            ? storage
            : throw new DataTypeException("Storage extent must name the exact complete admitted allocation.");
    }
}
