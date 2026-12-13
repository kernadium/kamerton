using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.Matrix;
using Kamerton.Educational.Kernels.NumericKernel;

namespace Kamerton.Educational.Kernels;

/// <summary>Scoped writes into one fresh, kernel-owned output before immutable publication.</summary>
/// <remarks>Copies share publication state; a ref struct alone does not provide unique ownership.</remarks>
internal readonly ref struct FreshMatrixWriter<StorageElement, StorageSemantics>
    where StorageElement : unmanaged
    where StorageSemantics : struct, INumericKernelStorage<StorageElement>
{
    private readonly OutputStorage? output;

    private FreshMatrixWriter(OutputStorage output)
    {
        this.output = output;
    }

    internal static FreshMatrixWriter<StorageElement, StorageSemantics> Allocate(ulong rows, ulong columns, string role)
    {
        TensorShape shape = MatrixMultiplication.CreateOutputShape(rows, columns);
        return new FreshMatrixWriter<StorageElement, StorageSemantics>(new OutputStorage(shape, role));
    }

    internal void Store(ulong row, ulong column, float value)
    {
        RequireOutput().Store(row, column, value);
    }

    internal TensorView Admit()
    {
        return RequireOutput().Admit();
    }

    private OutputStorage RequireOutput()
    {
        return output ?? throw new InvalidOperationException("No fresh output was allocated.");
    }

    private sealed class OutputStorage
    {
        private readonly TensorShape shape;
        private readonly string role;
        private readonly StorageElement[] storage;
        private bool published;

        internal OutputStorage(TensorShape shape, string role)
        {
            this.shape = shape;
            this.role = role;
            storage = NumericKernelTensor.Allocate<StorageElement>(shape.ElementCount, role);
        }

        internal void Store(ulong row, ulong column, float value)
        {
            RequireUnpublished();
            // Bounds are logical coordinates, not just a flattened allocation index:
            // column == width must not silently spill into the following row.
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(row, shape[0]);
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(column, shape[1]);
            int index = NumericKernelTensor.Index2D(row, column, shape[1]);
            storage[index] = StorageSemantics.Store(value, role);
        }

        internal TensorView Admit()
        {
            RequireUnpublished();
            TensorView result = TensorView.AdmitContiguous(storage, shape, StorageSemantics.ElementDType);
            // Every writer copy refers to this same owner. No copy can write after publication.
            published = true;
            return result;
        }

        private void RequireUnpublished()
        {
            if (published)
            {
                throw new InvalidOperationException("The output was already admitted.");
            }
        }
    }
}
