using System;
using System.Numerics;
using System.Runtime.InteropServices;
using Kamerton.Contracts.Semantics;
using Kamerton.DataTypes;
using Kamerton.Optimized.Kernels.Simd;
using Xunit;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Bitwise controls for independent output owners and unsplit gradient reductions.</summary>
public sealed class ParallelProjectionRestorationTests
{
    /// <summary>Verifies matrix row threading does not alter a cell's shared-dimension sum.</summary>
    [Theory]
    [InlineData(1, Label = "serial")]
    [InlineData(2, Label = "two_workers")]
    [InlineData(4, Label = "four_workers")]
    public void ShouldKeepMatrixBitsWhenOutputRowsUseDifferentWorkerDegrees(int degree)
    {
        // Given: Uneven rows, vector columns, and a scalar tail share immutable inputs.
        int columns = SimdExecution.LaneCount + 3;
        float[] left = Values(7 * 5);
        float[] right = Values(5 * columns);
        float[] leftBefore = (float[])left.Clone();
        float[] rightBefore = (float[])right.Clone();
        float[] expected = new float[7 * columns];
        SimdMatrixExecution.Multiply<float>(left, 7, 5, right, columns, expected);

        // When: The same register width executes with a different row partition degree.
        float[] actual = new float[expected.Length];
        SimdMatrixExecution.MultiplyRows<float>(left, 7, 5, right, columns, actual, degree);

        // Then: Every cell has identical bits and no input allocation has changed.
        AssertBits(expected, actual);
        AssertBits(leftBefore, left);
        AssertBits(rightBefore, right);
    }

    /// <summary>Verifies worker-owned BF16 matrix rows use identical vector and tail stores.</summary>
    [Theory]
    [InlineData(2, Label = "two_workers")]
    [InlineData(4, Label = "four_workers")]
    public void ShouldKeepBFloat16WordsWhenIndependentMatrixRowsAreThreaded(int degree)
    {
        // Given: Stored operands produce full-width BF16 results plus scalar column tails.
        int columns = SimdExecution.LaneCount + 3;
        BFloat16[] left = Array.ConvertAll(Values(7 * 5), value => DataTypeOperations.ConvertScalarToBFloat16(value));
        BFloat16[] right = Array.ConvertAll(Values(5 * columns), value =>
            DataTypeOperations.ConvertScalarToBFloat16(value)
        );
        BFloat16[] expected = new BFloat16[7 * columns];
        SimdMatrixExecution.Multiply<BFloat16>(left, 7, 5, right, columns, expected);

        // When: The same complete row reductions execute with fixed worker partitions.
        BFloat16[] actual = new BFloat16[expected.Length];
        SimdMatrixExecution.MultiplyRows<BFloat16>(left, 7, 5, right, columns, actual, degree);

        // Then: Stored output words are bitwise repeatable for every vector and tail element.
        for (int index = 0; index < expected.Length; index++)
        {
            Assert.Equal(
                BitConverter.BFloat16ToUInt16Bits(expected[index]),
                BitConverter.BFloat16ToUInt16Bits(actual[index])
            );
        }
    }

    /// <summary>Verifies a single output row can use disjoint column owners without changing any stored bit.</summary>
    [Theory]
    [InlineData(2, false, Label = "single-row-two-workers-fp32")]
    [InlineData(4, false, Label = "single-row-four-workers-fp32")]
    [InlineData(2, true, Label = "single-row-two-workers-bf16")]
    [InlineData(4, true, Label = "single-row-four-workers-bf16")]
    public void ShouldKeepMatrixBitsWhenOneOutputRowIsSplitAcrossWorkers(int degree, bool useBFloat16)
    {
        // Given: cancellation-sensitive products, uneven whole vectors between owners, and a scalar tail.
        int columns = (7 * SimdExecution.LaneCount) + 3;
        int sharedDimension = (2 * SimdExecution.LaneCount) + 3;
        float[] left = CancellationGradients(sharedDimension, 1);
        float[] right = Values(sharedDimension * columns);

        // When: the selected dtype executes once in serial and once with multiple column owners.
        var (expected, actual, leftUnchanged, rightUnchanged) = useBFloat16
            ? CompareRowWords<BFloat16>(
                Array.ConvertAll(left, value => DataTypeOperations.ConvertScalarToBFloat16(value)),
                Array.ConvertAll(right, value => DataTypeOperations.ConvertScalarToBFloat16(value)),
                columns,
                degree
            )
            : CompareRowWords<float>(left, right, columns, degree);

        // Then: each output and both input allocations retain exactly the same bits.
        Assert.Equal(expected, actual);
        Assert.True(leftUnchanged, "The left operand changed.");
        Assert.True(rightUnchanged, "The right operand changed.");
    }

    /// <summary>Verifies a worker owns each complete projection dot product and bias store.</summary>
    [Theory]
    [InlineData(1, Label = "serial")]
    [InlineData(2, Label = "two_workers")]
    [InlineData(4, Label = "four_workers")]
    public void ShouldKeepProjectionBitsWhenBatchRowsArePartitioned(int degree)
    {
        // Given: Seven batch rows use dot products containing full vectors and a tail.
        int inputWidth = SimdExecution.LaneCount + 3;
        float[] input = Values(7 * inputWidth);
        float[] weights = Values(5 * inputWidth);
        float[] bias = Values(5);
        float[] expected = new float[7 * 5];
        SimdProjectionExecution.ProjectWithBias<float>(input, 7, inputWidth, weights, 5, bias, expected);

        // When: Independent batch rows execute in fixed worker partitions.
        float[] actual = new float[expected.Length];
        SimdProjectionExecution.ProjectRowsWithBias<float>(input, 7, inputWidth, weights, 5, bias, actual, degree);

        // Then: Dot reductions, bias placement, and result stores remain bitwise identical.
        AssertBits(expected, actual);
    }

    /// <summary>Verifies parameter sums keep ascending batch order instead of split reductions.</summary>
    [Theory]
    [InlineData(1, Label = "serial")]
    [InlineData(2, Label = "two_workers")]
    [InlineData(4, Label = "four_workers")]
    public void ShouldKeepBatchReductionOrderWhenParameterRowsAreThreaded(int degree)
    {
        // Given: Cancellation-sensitive batch gradients and existing parameter accumulators.
        int inputWidth = SimdExecution.LaneCount + 3;
        float[] input = new float[7 * inputWidth];
        Array.Fill(input, 1.0F);
        float[] gradient = CancellationGradients(7, 5);
        float[] expectedWeight = Values(5 * inputWidth);
        float[] expectedBias = Values(5);
        float[] actualWeight = (float[])expectedWeight.Clone();
        float[] actualBias = (float[])expectedBias.Clone();
        ReferenceGradients(inputWidth, gradient, expectedWeight, expectedBias);

        // When: Each worker owns complete output-feature parameter rows across every batch.
        SimdProjectionExecution.AccumulateDenseGradientRows<float>(
            input,
            7,
            inputWidth,
            gradient,
            5,
            actualWeight,
            actualBias,
            degree
        );

        // Then: Independent batch-major scalar sums match exactly; no reduction was split.
        AssertBits(expectedWeight, actualWeight);
        AssertBits(expectedBias, actualBias);
    }

    /// <summary>Verifies lifecycle allocations with spare capacity expose only their live extent.</summary>
    [Fact]
    public void ShouldBoundWorkerInputWhenTensorBorrowsLargerOwnedStorage()
    {
        // Given: An engine-owned allocation has an inactive extra element.
        float[] storage = [1.0F, 2.0F, 99.0F];
        FloatTensor tensor = FloatTensor.BorrowOwnedStorage(
            storage,
            new Kamerton.Contracts.Semantics.TensorShape([1, 2]),
            StorageIdentity.ForOwner(storage),
            "bounded worker input"
        );
        float[] destination = new float[1];
        float[] right = [3.0F, 4.0F];

        // When: A matrix worker receives the bounded memory view rather than the whole array.
        SimdMatrixExecution.MultiplyRows<float>(tensor.BorrowMemory(), 1, 2, right, 1, destination, 1);

        // Then: The inactive capacity is neither read nor rejected as a logical shape mismatch.
        Assert.Equal(11.0F, destination[0]);
        Assert.Equal(99.0F, storage[2]);
    }

    /// <summary>Verifies a substantial explicit worker test retains serial sums for distinct input rows.</summary>
    [Theory]
    [InlineData(2, Label = "two_workers")]
    [InlineData(4, Label = "four_workers")]
    public void ShouldKeepLargeGradientBitsWhenExplicitOwnersReduceDistinctBatchRows(int degree)
    {
        // Given: Full registers/tails and differing input rows amplify incorrect shared-row scheduling.
        int width = (4 * SimdExecution.LaneCount) + 3;
        float[] input = Values(35 * width);
        float[] gradient = CancellationGradients(35, width);
        float[] expectedWeight = Values(width * width);
        float[] expectedBias = Values(width);
        float[] actualWeight = (float[])expectedWeight.Clone();
        float[] actualBias = (float[])expectedBias.Clone();
        SimdProjectionExecution.AccumulateDenseGradients<float>(
            input,
            35,
            width,
            gradient,
            width,
            expectedWeight,
            expectedBias
        );

        // When: Explicit independent output-feature owners process the same complete batch sums.
        SimdProjectionExecution.AccumulateDenseGradientRows<float>(
            input,
            35,
            width,
            gradient,
            width,
            actualWeight,
            actualBias,
            degree
        );

        // Then: All stored gradient bits match, including row selection and cancellation-sensitive order.
        AssertBits(expectedWeight, actualWeight);
        AssertBits(expectedBias, actualBias);
    }

    private static (byte[] Expected, byte[] Actual, bool LeftUnchanged, bool RightUnchanged) CompareRowWords<TStorage>(
        TStorage[] left,
        TStorage[] right,
        int columns,
        int degree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        byte[] leftBefore = MemoryMarshal.AsBytes(left.AsSpan()).ToArray();
        byte[] rightBefore = MemoryMarshal.AsBytes(right.AsSpan()).ToArray();
        TStorage[] expected = new TStorage[columns];
        TStorage[] actual = new TStorage[columns];
        SimdMatrixExecution.Multiply<TStorage>(left, 1, left.Length, right, columns, expected);
        SimdMatrixExecution.MultiplyRows<TStorage>(left, 1, left.Length, right, columns, actual, degree);
        return (
            MemoryMarshal.AsBytes(expected.AsSpan()).ToArray(),
            MemoryMarshal.AsBytes(actual.AsSpan()).ToArray(),
            MemoryMarshal.AsBytes(left.AsSpan()).SequenceEqual(leftBefore),
            MemoryMarshal.AsBytes(right.AsSpan()).SequenceEqual(rightBefore)
        );
    }

    private static float[] Values(int count)
    {
        float[] values = new float[count];
        for (int index = 0; index < count; index++)
        {
            values[index] = ((index % 11) - 5) * 0.125F;
        }

        return values;
    }

    private static float[] CancellationGradients(int batchSize, int outputWidth)
    {
        float[] sequence = [16777216.0F, 1.0F, -16777216.0F, 2.0F, -2.0F, 0.5F, 0.25F];
        float[] gradients = new float[batchSize * outputWidth];
        for (int batch = 0; batch < batchSize; batch++)
        {
            Array.Fill(gradients, sequence[batch % sequence.Length], batch * outputWidth, outputWidth);
        }

        return gradients;
    }

    private static void ReferenceGradients(int inputWidth, float[] gradient, float[] weight, float[] bias)
    {
        for (int batch = 0; batch < 7; batch++)
        {
            for (int feature = 0; feature < 5; feature++)
            {
                float upstream = gradient[(batch * 5) + feature];
                bias[feature] += upstream;
                for (int input = 0; input < inputWidth; input++)
                {
                    weight[(feature * inputWidth) + input] += upstream;
                }
            }
        }
    }

    private static void AssertBits(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int index = 0; index < expected.Length; index++)
        {
            Assert.Equal(
                BitConverter.SingleToUInt32Bits(expected[index]),
                BitConverter.SingleToUInt32Bits(actual[index])
            );
        }
    }
}
