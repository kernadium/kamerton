using System;

namespace Kamerton.Contracts.Semantics;

/// <summary>Shared representation-only validation for the nine-field view value.</summary>
internal static class TensorViewDescriptorAdmission
{
    internal static TensorViewClass ValidateAndClassify(TensorViewDescriptor descriptor)
    {
        ValidateRanks(descriptor);
        ValidateDType(descriptor.ElementDType);
        ValidatePositiveStrides(descriptor.StridesElements);
        ValidateAxisOrder(descriptor);
        ValidateBoundsAndNonoverlap(descriptor);
        return Classify(descriptor);
    }

    internal static ulong[] CanonicalStrides(TensorShape shape)
    {
        ulong[] strides = new ulong[shape.Rank];
        try
        {
            ulong nextStride = 1;
            for (int axis = shape.Rank - 1; axis >= 0; axis--)
            {
                strides[axis] = nextStride;
                nextStride = checked(nextStride * shape[axis]);
            }

            return strides;
        }
        catch (OverflowException error)
        {
            throw Invalid("Canonical row-major strides overflow checked arithmetic.", error);
        }
    }

    internal static byte[] IdentityAxes(int rank)
    {
        byte[] axes = new byte[rank];
        for (int axis = 0; axis < rank; axis++)
        {
            axes[axis] = checked((byte)axis);
        }

        return axes;
    }

    private static void ValidateRanks(TensorViewDescriptor descriptor)
    {
        int rank = descriptor.Shape.Rank;
        if (
            descriptor.StridesElements.Length != rank
            || descriptor.AxisOrder.Length != rank
            || descriptor.Transform.SourceAxisForLogicalAxis.Length != rank
            || descriptor.Transform.StepElements.Length != rank
        )
        {
            throw Invalid("Every tensor-view vector must have the declared rank.");
        }
    }

    private static void ValidateDType(ElementDType elementDType)
    {
        _ = ElementDTypeContract.GetId(elementDType);
    }

    private static void ValidatePositiveStrides(ReadOnlySpan<ulong> stridesElements)
    {
        foreach (ulong stride in stridesElements)
        {
            if (stride == 0)
            {
                throw Invalid("Tensor-view element strides must be positive.");
            }
        }
    }

    private static void ValidateAxisOrder(TensorViewDescriptor descriptor)
    {
        ReadOnlySpan<byte> axisOrder = descriptor.AxisOrder;
        Span<bool> seen = stackalloc bool[axisOrder.Length];
        foreach (byte axis in axisOrder)
        {
            if (axis >= axisOrder.Length || seen[axis])
            {
                throw Invalid("Axis order must be an exact permutation.");
            }

            seen[axis] = true;
        }

        Span<int> expected = stackalloc int[descriptor.Shape.Rank];
        for (int axis = 0; axis < expected.Length; axis++)
        {
            expected[axis] = axis;
        }

        SortSlowestToFastest(expected, descriptor.StridesElements);
        for (int position = 0; position < expected.Length; position++)
        {
            if (axisOrder[position] != expected[position])
            {
                throw Invalid("Axis order must match slowest-to-fastest stride order.");
            }
        }
    }

    private static void ValidateBoundsAndNonoverlap(TensorViewDescriptor descriptor)
    {
        if (descriptor.StorageExtentElements == 0)
        {
            throw Invalid("Storage extent must be positive.");
        }

        try
        {
            ulong maximumAddress = descriptor.StorageOffsetElements;
            for (int axis = 0; axis < descriptor.Shape.Rank; axis++)
            {
                maximumAddress = checked(
                    maximumAddress + checked((descriptor.Shape[axis] - 1) * descriptor.StridesElements[axis])
                );
            }

            if (maximumAddress >= descriptor.StorageExtentElements)
            {
                throw Invalid("Tensor-view maximum address exceeds storage extent.");
            }

            Span<int> varyingAxes = stackalloc int[descriptor.Shape.Rank];
            int varyingAxisCount = 0;
            for (int axis = 0; axis < descriptor.Shape.Rank; axis++)
            {
                if (descriptor.Shape[axis] > 1)
                {
                    varyingAxes[varyingAxisCount++] = axis;
                }
            }

            SortByAscendingStride(varyingAxes[..varyingAxisCount], descriptor.StridesElements);
            ulong coveredSpan = 1;
            foreach (int axis in varyingAxes[..varyingAxisCount])
            {
                if (descriptor.StridesElements[axis] < coveredSpan)
                {
                    throw Invalid("Tensor view fails the conservative nonoverlap proof.");
                }

                coveredSpan = checked(
                    coveredSpan + checked((descriptor.Shape[axis] - 1) * descriptor.StridesElements[axis])
                );
            }

            if (checked(descriptor.StorageOffsetElements + coveredSpan) > descriptor.StorageExtentElements)
            {
                throw Invalid("Tensor-view covered span exceeds storage extent.");
            }
        }
        catch (OverflowException error)
        {
            throw Invalid("Tensor-view extent overflows checked arithmetic.", error);
        }
    }

    private static TensorViewClass Classify(TensorViewDescriptor descriptor)
    {
        bool canonical = descriptor.StridesElements.SequenceEqual(CanonicalStrides(descriptor.Shape));
        bool identityAxisOrder = HasIdentityAxisOrder(descriptor.AxisOrder);
        bool contiguous = IsContiguous(descriptor, canonical, identityAxisOrder);
        bool transposed = IsTransposed(descriptor, identityAxisOrder);
        bool offsetContiguous = IsOffsetContiguous(descriptor, canonical);
        return (contiguous, transposed, offsetContiguous) switch
        {
            (true, _, _) => TensorViewClass.ContiguousZeroOffsetRowMajor,
            (_, true, _) => TensorViewClass.TransposedOrPermutedZeroOffset,
            (_, _, true) => TensorViewClass.OffsetContiguous,
            _ => TensorViewClass.StridedNoncontiguous,
        };
    }

    private static bool IsContiguous(TensorViewDescriptor descriptor, bool canonical, bool identityAxisOrder)
    {
        return descriptor.StorageOffsetElements == 0
            && canonical
            && identityAxisOrder
            && descriptor.Transform.IsIdentity;
    }

    private static bool IsTransposed(TensorViewDescriptor descriptor, bool identityAxisOrder)
    {
        return descriptor.StorageOffsetElements == 0
            && (!identityAxisOrder || descriptor.Transform.HasNonidentityPermutation);
    }

    private static bool IsOffsetContiguous(TensorViewDescriptor descriptor, bool canonical)
    {
        return descriptor.StorageOffsetElements != 0 && canonical && descriptor.Transform.IsIdentity;
    }

    private static bool HasIdentityAxisOrder(ReadOnlySpan<byte> axisOrder)
    {
        for (int axis = 0; axis < axisOrder.Length; axis++)
        {
            if (axisOrder[axis] != axis)
            {
                return false;
            }
        }

        return true;
    }

    private static void SortSlowestToFastest(Span<int> axes, ReadOnlySpan<ulong> strides)
    {
        for (int index = 1; index < axes.Length; index++)
        {
            int candidate = axes[index];
            int position = index;
            while (position > 0 && IsSlower(candidate, axes[position - 1], strides))
            {
                axes[position] = axes[position - 1];
                position--;
            }

            axes[position] = candidate;
        }
    }

    private static void SortByAscendingStride(Span<int> axes, ReadOnlySpan<ulong> strides)
    {
        for (int index = 1; index < axes.Length; index++)
        {
            int candidate = axes[index];
            int position = index;
            while (position > 0 && IsFaster(candidate, axes[position - 1], strides))
            {
                axes[position] = axes[position - 1];
                position--;
            }

            axes[position] = candidate;
        }
    }

    private static bool IsSlower(int leftAxis, int rightAxis, ReadOnlySpan<ulong> strides)
    {
        return strides[leftAxis] > strides[rightAxis]
            || (strides[leftAxis] == strides[rightAxis] && leftAxis < rightAxis);
    }

    private static bool IsFaster(int leftAxis, int rightAxis, ReadOnlySpan<ulong> strides)
    {
        return strides[leftAxis] < strides[rightAxis]
            || (strides[leftAxis] == strides[rightAxis] && leftAxis < rightAxis);
    }

    private static TensorViewDescriptorException Invalid(string message, Exception? innerException = null)
    {
        return new TensorViewDescriptorException(message, innerException);
    }
}

/// <summary>Reports a tensor descriptor that leaves the protected LAYOUT-001 domain.</summary>
/// <param name="message">Human-readable validation failure.</param>
/// <param name="innerException">Optional checked-arithmetic failure.</param>
public sealed class TensorViewDescriptorException(string message, Exception? innerException = null)
    : ArgumentException(message, innerException);
