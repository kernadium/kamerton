using System;
using Kamerton.Contracts.Semantics;

namespace Kamerton.Educational.DataType;

public sealed partial class TensorView
{
    /// <summary>Create a read-only logical transpose that aliases the same admitted storage.</summary>
    internal TensorView TransposeRankTwo()
    {
        if (Shape.Rank != 2)
        {
            throw new DataTypeException("A rank-two transpose requires a rank-two TensorView.");
        }

        TensorShape transposedShape = new([Shape[1], Shape[0]]);
        ulong[] transposedStrides = [StridesElements[1], StridesElements[0]];
        byte[] transposedAxisOrder = transposedStrides[0] >= transposedStrides[1] ? [0, 1] : [1, 0];
        byte[] transposedSourceAxes = [Transform.SourceAxisForLogicalAxis[1], Transform.SourceAxisForLogicalAxis[0]];
        ulong[] transposedSteps = [Transform.StepElements[1], Transform.StepElements[0]];
        NormalizedLayoutTransform transposedTransform = new(transposedSourceAxes, transposedSteps);

        try
        {
            TensorViewDescriptor descriptor = new(
                transposedShape,
                transposedStrides,
                StorageOffsetElements,
                StorageExtentElements,
                StorageIdentity,
                transposedAxisOrder,
                transposedTransform,
                ElementDType
            );
            return new TensorView(storage, descriptor);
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
                "Transposed tensor view descriptor overflows checked LAYOUT-001 arithmetic.",
                error
            );
        }
    }
}
