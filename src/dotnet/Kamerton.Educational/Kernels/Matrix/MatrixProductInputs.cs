using System;
using Kamerton.Educational.DataType;

namespace Kamerton.Educational.Kernels.Matrix;

/// <summary>Borrowed operands of one admitted matrix product, bound once before its scalar traversal.</summary>
internal readonly ref struct MatrixProductInputs<StorageElement>
    where StorageElement : unmanaged
{
    internal MatrixProductInputs(TensorView left, TensorView right)
    {
        Left = left;
        Right = right;
        LeftStorage = left.GetReadOnlyStorage<StorageElement>();
        RightStorage = right.GetReadOnlyStorage<StorageElement>();
    }

    internal TensorView Left { get; }
    internal TensorView Right { get; }
    internal ReadOnlySpan<StorageElement> LeftStorage { get; }
    internal ReadOnlySpan<StorageElement> RightStorage { get; }
}
