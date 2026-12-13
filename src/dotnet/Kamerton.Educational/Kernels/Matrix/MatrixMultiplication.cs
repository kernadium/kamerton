using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;

namespace Kamerton.Educational.Kernels.Matrix;

internal sealed record MatrixMultiplicationResult(
    TensorView Result,
    TensorViewClass LeftViewClass,
    TensorViewClass RightViewClass,
    string ExecutionDisposition,
    int MaterializationRecordCount
);

internal static class MatrixMultiplication
{
    internal const string DirectExecution = "direct_execution";

    internal static MatrixMultiplicationResult Execute(
        TensorView left,
        TensorView right,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        return executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ExecuteBinary32(left, right),
            EducationalExecutionProfile.Bfloat16Conformance => ExecuteBFloat16(left, right),
            _ => throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Execution profile is outside the closed educational set."
            ),
        };
    }

    private static MatrixMultiplicationResult ExecuteBinary32(TensorView left, TensorView right)
    {
        return ExecuteTyped<float, Binary32KernelStorage>(left, right);
    }

    private static MatrixMultiplicationResult ExecuteBFloat16(TensorView left, TensorView right)
    {
        return ExecuteTyped<BFloat16, BFloat16KernelStorage>(left, right);
    }

    private static MatrixMultiplicationResult ExecuteTyped<TStorage, TStorageSemantics>(
        TensorView left,
        TensorView right
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        if (left.ElementDType != TStorageSemantics.ElementDType || right.ElementDType != TStorageSemantics.ElementDType)
        {
            throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Matrix multiplication storage must match the resolved execution profile."
            );
        }

        if (left.Shape.Rank != 2 || right.Shape.Rank != 2)
        {
            throw new OperatorException(
                OperatorException.RankMismatch,
                "Matrix multiplication requires rank-two inputs."
            );
        }

        ulong outputRows = left.Shape[0];
        ulong sharedDimension = left.Shape[1];
        ulong outputColumns = right.Shape[1];
        if (sharedDimension != right.Shape[0])
        {
            throw new OperatorException(
                OperatorException.SharedDimensionMismatch,
                "Matrix multiplication shared dimensions differ."
            );
        }

        TensorShape outputShape = CreateOutputShape(outputRows, outputColumns);
        MatrixProductInputs<TStorage> inputs = new(left, right);
        TStorage[] result = NumericKernelTensor.Allocate<TStorage>(
            outputShape.ElementCount,
            "Matrix multiplication result"
        );
        for (ulong row = 0; row < outputRows; row++)
        {
            for (ulong column = 0; column < outputColumns; column++)
            {
                float sum = Element<TStorage, TStorageSemantics>(inputs, row, column);
                result[NumericKernelTensor.Index2D(row, column, outputColumns)] = TStorageSemantics.Store(
                    sum,
                    "Matrix multiplication result"
                );
            }
        }

        return new MatrixMultiplicationResult(
            TensorView.AdmitContiguous(result, outputShape, TStorageSemantics.ElementDType),
            left.ViewClass,
            right.ViewClass,
            DirectExecution,
            0
        );
    }

    internal static TensorShape CreateOutputShape(ulong rows, ulong columns)
    {
        try
        {
            return new TensorShape([rows, columns]);
        }
        catch (OverflowException error)
        {
            throw new OperatorException(OperatorException.ExtentOverflow, "Result shape overflowed.", error);
        }
    }

    /// <summary>Evaluates one ascending-shared scalar sum; its caller owns the declared output store.</summary>
    internal static float Element<StorageElement, StorageSemantics>(
        MatrixProductInputs<StorageElement> inputs,
        ulong row,
        ulong column
    )
        where StorageElement : unmanaged
        where StorageSemantics : struct, INumericKernelStorage<StorageElement>
    {
        if (HasContiguousDotRows(inputs.Left, inputs.Right))
        {
            return DotRows<StorageElement, StorageSemantics>(inputs, row, column);
        }

        return StridedElement<StorageElement, StorageSemantics>(inputs, row, column);
    }

    private static bool HasContiguousDotRows(TensorView left, TensorView right)
    {
        return left.Shape.Rank == 2
            && right.Shape.Rank == 2
            && left.Shape[1] > 0
            && left.Shape[1] == right.Shape[0]
            && left.StridesElements[1] == 1
            && right.StridesElements[0] == 1;
    }

    /// <summary>The example row and transposed weight column are physically contiguous borrowed rows.</summary>
    private static float DotRows<StorageElement, StorageSemantics>(
        MatrixProductInputs<StorageElement> inputs,
        ulong row,
        ulong column
    )
        where StorageElement : unmanaged
        where StorageSemantics : struct, INumericKernelStorage<StorageElement>
    {
        int count = checked((int)inputs.Left.Shape[1]);
        ReadOnlySpan<StorageElement> exampleRow = inputs.LeftStorage.Slice(
            inputs.Left.GetStorageIndex([row, 0]),
            count
        );
        ReadOnlySpan<StorageElement> weightRow = inputs.RightStorage.Slice(
            inputs.Right.GetStorageIndex([0, column]),
            count
        );
        float sum = 0.0F;
        for (int shared = 0; shared < count; shared++)
        {
            // Keep both finite-load roles, the ascending reduction, +0 accumulator and one completed output store.
            float leftValue = StorageSemantics.Load(exampleRow[shared], "Matrix multiplication left operand");
            float rightValue = StorageSemantics.Load(weightRow[shared], "Matrix multiplication right operand");
            float product = leftValue * rightValue;
            sum += product;
        }
        return sum;
    }

    /// <summary>
    /// Every other admitted layout keeps its exact typed strides; no transpose copy or materialization.
    /// </summary>
    private static float StridedElement<StorageElement, StorageSemantics>(
        MatrixProductInputs<StorageElement> inputs,
        ulong row,
        ulong column
    )
        where StorageElement : unmanaged
        where StorageSemantics : struct, INumericKernelStorage<StorageElement>
    {
        // LAYOUT-001/NUMERICS-001: result[row,column] is the ascending-shared sum of
        // left[row,shared] * right[shared,column], addressed through validated view strides.
        Span<ulong> leftIndices = stackalloc ulong[2];
        Span<ulong> rightIndices = stackalloc ulong[2];
        leftIndices[0] = row;
        rightIndices[1] = column;
        float sum = 0.0F;
        for (ulong shared = 0; shared < inputs.Left.Shape[1]; shared++)
        {
            leftIndices[1] = shared;
            rightIndices[0] = shared;
            float leftValue = StorageSemantics.Load(
                inputs.LeftStorage[inputs.Left.GetStorageIndex(leftIndices)],
                "Matrix multiplication left operand"
            );
            float rightValue = StorageSemantics.Load(
                inputs.RightStorage[inputs.Right.GetStorageIndex(rightIndices)],
                "Matrix multiplication right operand"
            );
            float product = leftValue * rightValue;
            sum += product;
        }

        return sum;
    }
}
