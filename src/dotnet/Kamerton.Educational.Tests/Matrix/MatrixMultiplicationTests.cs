using System;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.Matrix;
using Kamerton.Educational.Kernels.NumericKernel;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Matrix;

/// <summary>Verifies scalar matrix multiplication over admitted tensor views.</summary>
public sealed class WhenMatrixMultiplicationExecutes
{
    /// <summary>The contiguous row specialization preserves the generic layout's exact scalar reduction.</summary>
    [Fact]
    public void ShouldPreserveEveryOutputBitWhenContiguousDotRowsReplaceStridedIndexing()
    {
        // Given: Equal logical operands, one direct weight-row view and one padded strided view.
        TensorView left = Contiguous([1e8F, 1F, -1e8F, -1e8F, 0.1F, 1e8F], 2, 3);
        TensorView rows = Contiguous([1F, 1F, 1F, 0.1F, 0.3F, -0.2F], 2, 3).TransposeRankTwo();
        TensorView strided = View([1F, 0.1F, 99F, 1F, 0.3F, 99F, 1F, -0.2F], [3, 2], [3, 1], 0, [0, 1], [0, 1]);
        // When: The same operator selects a contiguous row dot or its unchanged generic stride path.
        MatrixMultiplicationResult direct = MatrixMultiplication.Execute(left, rows, Fp32Execution());
        MatrixMultiplicationResult generic = MatrixMultiplication.Execute(left, strided, Fp32Execution());
        // Then: Every stored bit agrees and neither path introduces materialization.
        Assert.Equal(
            MemoryMarshal.AsBytes(generic.Result.GetReadOnlyStorage<float>()).ToArray(),
            MemoryMarshal.AsBytes(direct.Result.GetReadOnlyStorage<float>()).ToArray()
        );
        Assert.Equal(0, BitConverter.SingleToInt32Bits(direct.Result.GetReadOnlyStorage<float>()[0]));
        Assert.Equal(0, direct.MaterializationRecordCount);
        Assert.Equal(0, generic.MaterializationRecordCount);
        Assert.Equal(TensorViewClass.TransposedOrPermutedZeroOffset, direct.RightViewClass);
        Assert.Equal(TensorViewClass.StridedNoncontiguous, generic.RightViewClass);
    }

    /// <summary>Verifies multiplication of compatible contiguous views.</summary>
    [Fact]
    public void ShouldMultiplyContiguousViewsWhenShapesMatch()
    {
        // Given: Compatible contiguous binary32 matrix views.
        TensorView left = Contiguous([1, 2, 3, 4, 5, 6], 2, 3);
        TensorView right = Contiguous([7, 8, 9, 10, 11, 12], 3, 2);
        ValidatedExecutionConfiguration profile = Fp32Execution();

        // When: Matrix multiplication evaluates both views.
        MatrixMultiplicationResult execution = MatrixMultiplication.Execute(left, right, profile);
        TensorView result = execution.Result;

        // Then: The result, layout, storage identity, and direct route are exact.
        Assert.Equal([58F, 64F, 139F, 154F], result.GetReadOnlyStorage<float>().ToArray());
        Assert.Equal((ulong)0, result.StorageOffsetElements);
        Assert.Equal((ulong)4, result.StorageExtentElements);
        Assert.Equal([(ulong)2, 1], result.StridesElements.ToArray());
        Assert.NotEqual(left.StorageIdentity, result.StorageIdentity);
        Assert.NotEqual(right.StorageIdentity, result.StorageIdentity);
        Assert.Equal(TensorViewClass.ContiguousZeroOffsetRowMajor, execution.LeftViewClass);
        Assert.Equal(TensorViewClass.ContiguousZeroOffsetRowMajor, execution.RightViewClass);
        Assert.Equal(MatrixMultiplication.DirectExecution, execution.ExecutionDisposition);
        Assert.Equal(0, execution.MaterializationRecordCount);
    }

    /// <summary>Verifies direct evaluation of transposed and offset views.</summary>
    [Fact]
    public void ShouldMultiplyWithoutMaterializingWhenViewsAreTransposedAndOffset()
    {
        // Given: Compatible transposed and offset binary32 matrix views.
        TensorView left = View([1, 4, 2, 5, 3, 6], [2, 3], [1, 2], 0, [1, 0], [1, 0]);
        TensorView right = View([99, 7, 8, 9, 10, 11, 12], [3, 2], [2, 1], 1, [0, 1], [0, 1]);
        ValidatedExecutionConfiguration profile = Fp32Execution();

        // When: Matrix multiplication evaluates both noncanonical views.
        MatrixMultiplicationResult execution = MatrixMultiplication.Execute(left, right, profile);

        // Then: The exact result is produced directly without materialization.
        Assert.Equal([58F, 64F, 139F, 154F], execution.Result.GetReadOnlyStorage<float>().ToArray());
        Assert.Equal(TensorViewClass.TransposedOrPermutedZeroOffset, execution.LeftViewClass);
        Assert.Equal(TensorViewClass.OffsetContiguous, execution.RightViewClass);
        Assert.Equal(MatrixMultiplication.DirectExecution, execution.ExecutionDisposition);
        Assert.Equal(0, execution.MaterializationRecordCount);
    }

    /// <summary>Verifies direct evaluation of a supported strided view.</summary>
    [Fact]
    public void ShouldMultiplyWithoutMaterializingWhenViewIsStrided()
    {
        // Given: A contiguous left operand and a supported strided right operand.
        TensorView left = Contiguous([1, 2, 3, 4, 5, 6], 2, 3);
        TensorView right = View([7, 8, 99, 9, 10, 99, 11, 12], [3, 2], [3, 1], 0, [0, 1], [0, 1]);
        ValidatedExecutionConfiguration profile = Fp32Execution();

        // When: Matrix multiplication evaluates the strided view directly.
        MatrixMultiplicationResult execution = MatrixMultiplication.Execute(left, right, profile);

        // Then: The exact result and strided classification require no materialization.
        Assert.Equal([58F, 64F, 139F, 154F], execution.Result.GetReadOnlyStorage<float>().ToArray());
        Assert.Equal(TensorViewClass.StridedNoncontiguous, execution.RightViewClass);
        Assert.Equal(MatrixMultiplication.DirectExecution, execution.ExecutionDisposition);
        Assert.Equal(0, execution.MaterializationRecordCount);
    }

    /// <summary>Verifies bf16 round-in, fp32 accumulation, and bf16 round-out.</summary>
    [Fact]
    public void ShouldUseBFloat16StorageWhenBFloat16ProfileIsResolved()
    {
        // Given: Compatible bfloat16 operands and the authenticated bfloat16 profile.
        TensorView left = BFloat16Contiguous([1F, 2F, 3F, 4F, 5F, 6F], 2, 3);
        TensorView right = BFloat16Contiguous([7F, 8F, 9F, 10F, 11F, 12F], 3, 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);

        // When: Matrix multiplication evaluates the monomorphic bfloat16 route.
        MatrixMultiplicationResult result = MatrixMultiplication.Execute(left, right, execution);

        // Then: Exact bfloat16 result bits are retained after fp32 accumulation.
        Assert.Equal(ElementDType.BFloat16, result.Result.ElementDType);
        Assert.Equal(
            [0x4268, 0x4280, 0x430B, 0x431A],
            result
                .Result.GetReadOnlyStorage<BFloat16>()
                .ToArray()
                .Select(value => (int)BitConverter.BFloat16ToUInt16Bits(value))
        );
    }

    /// <summary>Verifies the dot product is not rounded to bf16 after each addition.</summary>
    [Fact]
    public void ShouldAccumulateInBinary32WhenBFloat16ResultIsStored()
    {
        // Given: A known answer that separates fp32 accumulation from per-add bf16 rounding.
        TensorView left = BFloat16Bits([0xBDF7, 0xBE75, 0x3DE4], 1, 3);
        TensorView right = BFloat16Bits([0x4014, 0xBFB7, 0xBF5C], 3, 1);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);

        // When: Matrix multiplication executes its fp32 accumulator route.
        MatrixMultiplicationResult result = MatrixMultiplication.Execute(left, right, execution);

        // Then: The single final store differs from a prematurely rounded accumulator.
        Assert.Equal(0xBD05, BitConverter.BFloat16ToUInt16Bits(result.Result.GetReadOnlyStorage<BFloat16>()[0]));
    }

    /// <summary>Verifies execution identity and operand storage cannot silently diverge.</summary>
    [Fact]
    public void ShouldRejectStorageWhenResolvedProfileNamesDifferentDType()
    {
        // Given: Binary32 operands paired with a resolved bfloat16 execution profile.
        TensorView left = Contiguous([1, 2, 3, 4], 2, 2);
        TensorView right = Contiguous([1, 2, 3, 4], 2, 2);
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Bfloat16Conformance);

        // When: Matrix multiplication authenticates the storage boundary.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            MatrixMultiplication.Execute(left, right, execution)
        );

        // Then: Silent fp32 execution under a bfloat16 identity is refused.
        Assert.Equal(OperatorException.UnsupportedViewOrDtype, error.Code);
    }

    /// <summary>Verifies nonfinite operands fail before a result becomes observable.</summary>
    [Fact]
    public void ShouldRefuseWhenAnyStrictOperandIsNonFinite()
    {
        // Given: One nonfinite logical operand in otherwise compatible binary32 views.
        TensorView left = Contiguous([1F, float.PositiveInfinity, 3F, 4F], 2, 2);
        TensorView right = Contiguous([1F, 2F, 3F, 4F], 2, 2);
        ValidatedExecutionConfiguration execution = Fp32Execution();

        // When: The strict scalar loop reaches the nonfinite operand.
        void Multiply()
        {
            _ = MatrixMultiplication.Execute(left, right, execution);
        }

        // Then: No result object is returned with partial values.
        Assert.Throws<NonFiniteException>(Multiply);
    }

    /// <summary>Verifies the operator remains an fp32-monomorphic kernel.</summary>
    [Fact]
    public void ShouldRejectNonBinary32StorageWhenEvaluationBegins()
    {
        // Given: A binary64 left operand and a binary32 right operand.
        TensorView left = TensorView.AdmitContiguous(
            [1.0D, 2.0D, 3.0D, 4.0D],
            new TensorShape([2, 2]),
            ElementDType.Binary64
        );
        TensorView right = Contiguous([1, 2, 3, 4], 2, 2);
        ValidatedExecutionConfiguration execution = Fp32Execution();

        // When: The binary32-only operator attempts to evaluate the operands.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            MatrixMultiplication.Execute(left, right, execution)
        );

        // Then: Evaluation rejects the unsupported dtype.
        Assert.Equal(OperatorException.UnsupportedViewOrDtype, error.Code);
    }

    /// <summary>Verifies rejection of operands whose ranks are invalid.</summary>
    [Fact]
    public void ShouldRejectRankMismatchWhenEvaluationBegins()
    {
        // Given: A rank-one left operand and a rank-two right operand.
        TensorView left = View([1, 2], [2], [1], 0, [0], [0]);
        TensorView right = Contiguous([1, 2, 3, 4], 2, 2);
        ValidatedExecutionConfiguration execution = Fp32Execution();

        // When: Matrix multiplication attempts to evaluate the operands.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            MatrixMultiplication.Execute(left, right, execution)
        );

        // Then: Evaluation reports the rank mismatch.
        Assert.Equal(OperatorException.RankMismatch, error.Code);
    }

    /// <summary>Verifies rejection of mismatched shared dimensions.</summary>
    [Fact]
    public void ShouldRejectSharedDimensionMismatchWhenEvaluationBegins()
    {
        // Given: Rank-two operands with unequal shared dimensions.
        TensorView left = Contiguous([1, 2, 3, 4, 5, 6], 2, 3);
        TensorView right = Contiguous([1, 2, 3, 4], 2, 2);
        ValidatedExecutionConfiguration execution = Fp32Execution();

        // When: Matrix multiplication attempts to evaluate the operands.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            MatrixMultiplication.Execute(left, right, execution)
        );

        // Then: Evaluation reports the shared-dimension mismatch.
        Assert.Equal(OperatorException.SharedDimensionMismatch, error.Code);
    }

    private static TensorView Contiguous(float[] storage, ulong rows, ulong columns)
    {
        return TensorView.AdmitContiguous(storage, new TensorShape([rows, columns]), ElementDType.Binary32);
    }

    private static ValidatedExecutionConfiguration Fp32Execution()
    {
        return new ValidatedExecutionConfiguration(EducationalExecutionProfile.Fp32Diagnostic);
    }

    private static TensorView BFloat16Contiguous(float[] values, ulong rows, ulong columns)
    {
        BFloat16[] storage = [.. values.Select(value => BFloat16KernelStorage.Store(value, "test operand"))];
        return TensorView.AdmitContiguous(storage, new TensorShape([rows, columns]), ElementDType.BFloat16);
    }

    private static TensorView BFloat16Bits(ushort[] bits, ulong rows, ulong columns)
    {
        BFloat16[] storage = [.. bits.Select(BitConverter.UInt16BitsToBFloat16)];
        return TensorView.AdmitContiguous(storage, new TensorShape([rows, columns]), ElementDType.BFloat16);
    }

    private static TensorView View(
        float[] storage,
        ulong[] dimensions,
        ulong[] strides,
        ulong offset,
        byte[] axisOrder,
        byte[] transformAxes
    )
    {
        TensorShape shape = new(dimensions);
        ulong[] steps = new ulong[dimensions.Length];
        Array.Fill(steps, 1UL);
        return TensorView.Admit(
            storage,
            shape,
            strides,
            offset,
            checked((ulong)storage.LongLength),
            axisOrder,
            new NormalizedLayoutTransform(transformAxes, steps),
            ElementDType.Binary32
        );
    }
}
