using System;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using Kamerton.DataTypes;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Simd;
using Kamerton.Optimized.Optimizer;
using Xunit;
using static Kamerton.Optimized.Tests.Optimizer.OptimizerFacadeTestContext;
using static Kamerton.Optimized.Tests.Optimizer.WhenOptimizedQ8MomentBlocksAreTranscoded;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>
/// Verifies bitwise equivalence for feature-partitioned forward projections, four-row register-tiled
/// matrix multiplication, zero-read overwrite gradient accumulation, and 512-bit AdamW updates.
/// </summary>
public sealed class OptimizedSimdTiledKernelTests
{
    /// <summary>Verifies single-row and multi-batch tiled projections match serial execution bit-for-bit.</summary>
    /// <param name="batchSize">Batch count covering single-row, exact-4, remainder, and full multi-batch paths.</param>
    /// <param name="useBFloat16">Whether BF16 storage is used.</param>
    /// <param name="includeBias">Whether bias addition is enabled.</param>
    [Theory]
    [InlineData(1, false, true, Label = "b1-fp32-biased")]
    [InlineData(1, true, false, Label = "b1-bf16-unbiased")]
    [InlineData(2, false, true, Label = "b2-fp32-biased")]
    [InlineData(3, true, true, Label = "b3-bf16-biased")]
    [InlineData(4, true, true, Label = "b4-bf16-biased")]
    [InlineData(5, false, false, Label = "b5-fp32-unbiased")]
    [InlineData(9, true, true, Label = "b9-bf16-biased")]
    [InlineData(17, false, true, Label = "b17-fp32-biased")]
    public void ShouldMatchSerialProjectionBitForBitWhenFeaturePartitionsRun(
        int batchSize,
        bool useBFloat16,
        bool includeBias
    )
    {
        // Given: Widths spanning multiple SIMD vectors plus a scalar tail and distinct cancellation-sensitive rows.
        int inputWidth = (2 * SimdExecution.LaneCount) + 5;
        int outputWidth = (3 * SimdExecution.LaneCount) + 7;

        // When: Serial, unprepared parallel, and prepared parallel projections run on identical operands.
        (byte[] expected, byte[] actual, byte[] preparedActual) = useBFloat16
            ? RunProjectionComparison<BFloat16>(batchSize, inputWidth, outputWidth, includeBias)
            : RunProjectionComparison<float>(batchSize, inputWidth, outputWidth, includeBias);

        // Then: Every stored element word is bit-for-bit identical across serial, unprepared, and prepared paths.
        Assert.Equal(expected, actual);
        Assert.Equal(expected, preparedActual);
    }

    /// <summary>Verifies tiled, column-vector, narrow-width, small-row, and serial GEMM match scalar order.</summary>
    /// <param name="leftRows">Row count covering 1, 2..3, 4, remainder, and multi-tile cases.</param>
    /// <param name="columnLanes">Right width in SIMD lane multiples across all lane widths.</param>
    /// <param name="columnTail">Scalar column tail appended beyond the SIMD lane multiple.</param>
    /// <param name="maximumDegree">Worker cap covering serial, four-core, and sixteen-core partitioning.</param>
    /// <param name="useBFloat16">Whether BF16 storage is used.</param>
    [Theory]
    [InlineData(1, 5, 3, 4, false, Label = "r1-5lanes3-d4-fp32")]
    [InlineData(4, 5, 3, 4, true, Label = "r4-5lanes3-d4-bf16")]
    [InlineData(5, 5, 3, 4, false, Label = "r5-5lanes3-d4-fp32")]
    [InlineData(9, 5, 3, 4, true, Label = "r9-5lanes3-d4-bf16")]
    [InlineData(4, 4, 0, 4, true, Label = "r4-4lanes-d4-bf16")]
    [InlineData(4, 8, 3, 4, false, Label = "r4-8lanes3-d4-wide-fp32")]
    [InlineData(4, 1, 3, 4, false, Label = "r4-1lane3-d4-narrow-fallback-fp32")]
    [InlineData(4, 4, 0, 1, true, Label = "r4-4lanes-d1-serial-bf16")]
    [InlineData(1, 5, 3, 16, false, Label = "r1-5lanes3-d16-fp32")]
    [InlineData(2, 6, 0, 16, false, Label = "r2-6lanes-d16-fp32")]
    [InlineData(3, 8, 0, 16, true, Label = "r3-8lanes-d16-bf16")]
    [InlineData(4, 4, 0, 16, true, Label = "r4-4lanes-d16-bf16")]
    [InlineData(5, 5, 3, 16, false, Label = "r5-5lanes3-d16-fp32")]
    [InlineData(5, 32, 3, 16, true, Label = "r5-32lanes3-d16-wide-bf16")]
    [InlineData(9, 10, 10, 16, true, Label = "r9-10lanes10-d16-bf16")]
    [InlineData(16, 4, 0, 16, false, Label = "r16-4lanes-d16-fp32")]
    [InlineData(17, 10, 10, 16, false, Label = "r17-10lanes10-d16-fp32")]
    public void ShouldMatchScalarAscendingOrderWhenTiledMatrixMultiplyRuns(
        int leftRows,
        int columnLanes,
        int columnTail,
        int maximumDegree,
        bool useBFloat16
    )
    {
        // Given: Lane-relative shared dimension and narrow/wide/tail column extents covering all partition paths.
        int sharedDimension = SimdExecution.LaneCount + 3;
        int rightColumns = (columnLanes * SimdExecution.LaneCount) + columnTail;

        // When: Tiled MultiplyRows runs at the requested worker cap alongside exact ascending-shared scalar reference.
        (byte[] expected, byte[] actual) = useBFloat16
            ? RunMatrixComparison<BFloat16>(leftRows, sharedDimension, rightColumns, maximumDegree)
            : RunMatrixComparison<float>(leftRows, sharedDimension, rightColumns, maximumDegree);

        // Then: Every matrix cell preserves exact ascending shared-dimension rounding bits.
        Assert.Equal(expected, actual);
    }

    /// <summary>Verifies overwrite gradient accumulation never reads prior garbage and preserves signed zero.</summary>
    /// <param name="batchSize">Batch count covering single-row and multi-batch ascending reductions.</param>
    [Theory]
    [InlineData(1, Label = "single-row-signed-zero")]
    [InlineData(6, Label = "six-rows-ascending")]
    public void ShouldIgnoreUninitializedDestinationAndPreserveSignedZeroWhenOverwriteIsEnabled(int batchSize)
    {
        // Given: A NaN-poisoned destination and inputs producing -0.0F products alongside cancellation terms.
        int inputWidth = (4 * SimdExecution.LaneCount) + 5;
        int outputWidth = 11;
        float[] input = CreatePatternedValues(batchSize * inputWidth);
        input[0] = -0.0F;
        input[inputWidth - 1] = -0.0F;
        float[] resultGradient = CreatePatternedValues(batchSize * outputWidth);
        resultGradient[0] = 0.0F;
        float[] zeroedWeight = new float[outputWidth * inputWidth];
        float[] zeroedBias = new float[outputWidth];
        SimdProjectionExecution.AccumulateDenseGradients<float>(
            input,
            batchSize,
            inputWidth,
            resultGradient,
            outputWidth,
            zeroedWeight,
            zeroedBias
        );

        float[] poisonedWeight = new float[outputWidth * inputWidth];
        float[] poisonedBias = new float[outputWidth];
        Array.Fill(poisonedWeight, float.NaN);
        Array.Fill(poisonedBias, float.NaN);

        // When: Overwrite gradient computation runs on the NaN-poisoned uninitialized buffers.
        SimdProjectionExecution.AccumulateDenseGradientRows<float>(
            input,
            batchSize,
            inputWidth,
            resultGradient,
            outputWidth,
            poisonedWeight,
            poisonedBias,
            maximumDegree: 4,
            overwrite: true
        );

        // Then: No NaN leaks from prior memory and every weight and bias bit (including +0.0F) matches exactly.
        Assert.Equal(ToBits(zeroedWeight), ToBits(poisonedWeight));
        Assert.Equal(ToBits(zeroedBias), ToBits(poisonedBias));
    }

    /// <summary>Verifies 512-bit AdamW block updates match scalar Apply and replay faults on lane boundaries.</summary>
    /// <param name="length">Span length spanning exact 512-bit vector multiples and scalar tails.</param>
    [Theory]
    [InlineData(16, Label = "vec512-exact")]
    [InlineData(17, Label = "vec512-tail-1")]
    [InlineData(35, Label = "vec512-double-tail-3")]
    public void ShouldMatchScalarAdamWAndReplayBoundaryFaultsWhenVector512Runs(int length)
    {
        // Given: Patterned valid AdamW inputs and an identical scalar reference copy.
        AdamWParameterUpdatePlan parameterPlan = AdamWUpdateLaw.CreateParameterPlan(
            HybridOptimizer(),
            Descriptor(length)
        );
        AdamWCohortUpdatePlan cohortPlan = AdamWUpdateLaw.BindCohort(0.9F, 0.99F);
        float[] pVec = CreatePatternedValues(length);
        float[] gradients = CreatePatternedValues(length, seed: 3);
        float[] mVec = CreatePatternedValues(length, seed: 7);
        float[] vVec = Array.ConvertAll(CreatePatternedValues(length, seed: 11), MathF.Abs);
        float[] pScalar = (float[])pVec.Clone();
        float[] mScalar = (float[])mVec.Clone();
        float[] vScalar = (float[])vVec.Clone();

        // When: Vectorized ApplyBlock and scalar Apply run on the valid inputs, then a lane-15 fault is injected.
        AdamWUpdateLaw.ApplyBlock(parameterPlan, cohortPlan, pVec, gradients, mVec, vVec);
        for (int index = 0; index < length; index++)
        {
            AdamWElementUpdate update = AdamWUpdateLaw.Apply(
                parameterPlan,
                cohortPlan,
                pScalar[index],
                gradients[index],
                mScalar[index],
                vScalar[index]
            );
            pScalar[index] = update.MasterParameter;
            mScalar[index] = update.FirstMoment;
            vScalar[index] = update.SecondMoment;
        }

        // Then: Every bit matches scalar Apply, and a high-lane overflow replays the exact NonFiniteException role.
        Assert.Equal(ToBits(pScalar), ToBits(pVec));
        Assert.Equal(ToBits(mScalar), ToBits(mVec));
        Assert.Equal(ToBits(vScalar), ToBits(vVec));
        gradients[15] = 3.0E20F;
        NonFiniteException error = Assert.Throws<NonFiniteException>(() =>
            AdamWUpdateLaw.ApplyBlock(parameterPlan, cohortPlan, pVec, gradients, mVec, vVec)
        );
        Assert.Contains("gradient square", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Verifies a slow worker wakes a parked PreparedRowExecution caller cleanly across reuses.</summary>
    [Fact]
    public void ShouldWakeParkedCallerWhenWorkerPartitionOutlivesSpinBudget()
    {
        // Given: A two-partition PreparedRowExecution where one worker blocks past the brief spin threshold.
        PreparedRowExecution prepared = new(2, 2);
        int[] visits = new int[2];

        // When: The first call parks the caller on the completion monitor and the second call reuses the owner.
        prepared.Run(row =>
        {
            if (row == 1)
            {
                Thread.Sleep(25);
            }

            Interlocked.Increment(ref visits[row]);
        });
        prepared.Run(row => Interlocked.Increment(ref visits[row]));

        // Then: Both partitions completed cleanly on every call without deadlocking or missing wakeups.
        Assert.Equal([2, 2], visits);
    }

    private static (byte[] Expected, byte[] Actual, byte[] PreparedActual) RunProjectionComparison<TStorage>(
        int batchSize,
        int inputWidth,
        int outputWidth,
        bool includeBias
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        TStorage[] input = CreateStorageValues<TStorage>(batchSize * inputWidth, seed: 1);
        TStorage[] weight = CreateStorageValues<TStorage>(outputWidth * inputWidth, seed: 5);
        TStorage[] bias = includeBias ? CreateStorageValues<TStorage>(outputWidth, seed: 9) : [];
        TStorage[] expected = new TStorage[batchSize * outputWidth];
        TStorage[] actual = new TStorage[batchSize * outputWidth];
        TStorage[] preparedActual = new TStorage[batchSize * outputWidth];
        for (int batch = 0; batch < batchSize; batch++)
        {
            ReadOnlySpan<TStorage> inputRow = input.AsSpan(batch * inputWidth, inputWidth);
            for (int feature = 0; feature < outputWidth; feature++)
            {
                float dot = SimdMatrixExecution.Dot<TStorage>(
                    inputRow,
                    weight.AsSpan(feature * inputWidth, inputWidth)
                );
                if (includeBias)
                {
                    dot += float.CreateChecked(bias[feature]);
                }

                expected[(batch * outputWidth) + feature] = SimdFloatingStorage<TStorage>.Round(dot);
            }
        }

        SimdProjectionExecution.ProjectRowsWithBias<TStorage>(
            input,
            batchSize,
            inputWidth,
            weight,
            outputWidth,
            bias,
            actual,
            maximumDegree: 16
        );
        PreparedProjectionRows<TStorage> prepared = new(batchSize, maximumDegree: 16, outputWidth: outputWidth);
        SimdProjectionExecution.ProjectRowsWithBias<TStorage>(
            input,
            batchSize,
            inputWidth,
            weight,
            outputWidth,
            bias,
            preparedActual,
            maximumDegree: 16,
            prepared: prepared
        );
        return (
            MemoryMarshal.AsBytes(expected.AsSpan()).ToArray(),
            MemoryMarshal.AsBytes(actual.AsSpan()).ToArray(),
            MemoryMarshal.AsBytes(preparedActual.AsSpan()).ToArray()
        );
    }

    private static (byte[] Expected, byte[] Actual) RunMatrixComparison<TStorage>(
        int leftRows,
        int sharedDimension,
        int rightColumns,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        TStorage[] left = CreateStorageValues<TStorage>(leftRows * sharedDimension, seed: 2);
        TStorage[] right = CreateStorageValues<TStorage>(sharedDimension * rightColumns, seed: 6);
        TStorage[] expected = new TStorage[leftRows * rightColumns];
        TStorage[] actual = new TStorage[leftRows * rightColumns];
        for (int row = 0; row < leftRows; row++)
        {
            for (int col = 0; col < rightColumns; col++)
            {
                float sum = 0.0F;
                for (int shared = 0; shared < sharedDimension; shared++)
                {
                    sum +=
                        float.CreateChecked(left[(row * sharedDimension) + shared])
                        * float.CreateChecked(right[(shared * rightColumns) + col]);
                }

                expected[(row * rightColumns) + col] = SimdFloatingStorage<TStorage>.Round(sum);
            }
        }

        SimdMatrixExecution.MultiplyRows<TStorage>(
            left,
            leftRows,
            sharedDimension,
            right,
            rightColumns,
            actual,
            maximumDegree: maximumDegree
        );
        return (MemoryMarshal.AsBytes(expected.AsSpan()).ToArray(), MemoryMarshal.AsBytes(actual.AsSpan()).ToArray());
    }

    private static TStorage[] CreateStorageValues<TStorage>(int count, int seed)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        float[] raw = CreatePatternedValues(count, seed);
        TStorage[] values = new TStorage[count];
        for (int index = 0; index < count; index++)
        {
            values[index] = SimdFloatingStorage<TStorage>.Round(raw[index]);
        }

        return values;
    }

    private static float[] CreatePatternedValues(int count, int seed = 0)
    {
        float[] values = new float[count];
        for (int index = 0; index < count; index++)
        {
            values[index] = ((((index * 23) + (seed * 17)) % 79) - 39) / 32.0F;
        }

        return values;
    }

    private static uint[] ToBits(float[] values)
    {
        return Array.ConvertAll(values, BitConverter.SingleToUInt32Bits);
    }
}

/// <summary>Verifies tile and worker counts planned for narrow four-row and single-row matrices.</summary>
public sealed class OptimizedMatrixPartitionPlanningTests
{
    /// <summary>Verifies four-row narrow matrices parallelize across rows even on 2..4 worker hosts.</summary>
    /// <param name="leftRows">Row count in the single-row tile planner.</param>
    /// <param name="requestedWorkers">Host physical-core worker cap.</param>
    /// <param name="expectedTiles">Expected total tile count.</param>
    /// <param name="expectedOwners">Expected parallel owner count.</param>
    [Theory]
    [InlineData(4, 2, 4, 2, Label = "r4-two-workers")]
    [InlineData(4, 3, 4, 3, Label = "r4-three-workers")]
    [InlineData(4, 4, 4, 4, Label = "r4-four-workers")]
    [InlineData(4, 16, 16, 16, Label = "r4-sixteen-workers")]
    [InlineData(1, 16, 4, 4, Label = "r1-narrow-caps-at-vector-tiles")]
    public void ShouldPlanParallelTilesWhenFourRowNarrowMatrixRunsOnFewWorkers(
        int leftRows,
        int requestedWorkers,
        int expectedTiles,
        int expectedOwners
    )
    {
        // Given: A four-vector-wide right matrix (64 columns on AVX-512) and the requested worker cap.
        int rightColumns = 4 * SimdExecution.LaneCount;

        // When: The single-row tile planner computes slices, tiles, and worker owners.
        (_, _, int tileCount, int owners) = SimdMatrixPartitioning.PlanSingleRowTiles(
            leftRows,
            rightColumns,
            requestedWorkers
        );

        // Then: Four-row narrow shapes stay parallel for 2..4 workers and narrow single rows cap at tile count.
        Assert.Equal(expectedTiles, tileCount);
        Assert.Equal(expectedOwners, owners);
    }
}
