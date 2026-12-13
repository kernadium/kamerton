using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;

namespace Kamerton.OptimizerSupport;

internal sealed partial class Binary32MomentStorage
{
    internal static Binary32MomentStorage CreateAuthenticated(
        TensorShape shape,
        OptimizerMomentKind momentKind,
        ReadOnlySpan<float> source
    )
    {
        ArgumentNullException.ThrowIfNull(shape);
        RequireMomentKind(momentKind);
        int expectedLength = OptimizerArrayAllocation.RequireLength(shape.ElementCount, "moment tensor");
        if (source.Length != expectedLength)
        {
            throw new OptimizerException("Binary32 moment length does not match its logical shape.");
        }
        float[] captured = OptimizerArrayAllocation.Allocate<float>(shape.ElementCount, "moment tensor");
        source.CopyTo(captured);
        RequireValues(momentKind, captured);
        return new Binary32MomentStorage(shape, captured);
    }

    internal static void RequireValues(OptimizerMomentKind momentKind, ReadOnlySpan<float> values)
    {
        RequireMomentKind(momentKind);
        foreach (float value in values)
        {
            DataTypeOperations.ValidateFinite(value, "Binary32 moment");
            if (momentKind == OptimizerMomentKind.Second && value < 0.0F)
            {
                throw new OptimizerException("Second-moment entries must be nonnegative.");
            }
        }
    }

    private static void RequireMomentKind(OptimizerMomentKind momentKind)
    {
        if (momentKind is not OptimizerMomentKind.First and not OptimizerMomentKind.Second)
        {
            throw new OptimizerException("Moment kind is outside the closed Adam registry.");
        }
    }
}

internal sealed partial class BlockwiseQ8MomentStorage
{
    internal static BlockwiseQ8MomentStorage CreateAuthenticated(
        IParameterShape descriptor,
        OptimizerMomentKind momentKind,
        ReadOnlySpan<byte> sourceCodes,
        ReadOnlySpan<float> sourceScales
    )
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        if (momentKind is not OptimizerMomentKind.First and not OptimizerMomentKind.Second)
        {
            throw new OptimizerException("Moment kind is outside the closed Adam registry.");
        }

        OptimizerQ8Codebooks.EnsureAuthenticated();
        int expectedCodeCount = OptimizerArrayAllocation.RequireLength(descriptor.Shape.ElementCount, "moment code");
        int expectedScaleCount = OptimizerArrayAllocation.RequireLength(
            OptimizerMomentShape.GetScaleCount(descriptor.Shape),
            "moment scale"
        );
        if (sourceCodes.Length != expectedCodeCount || sourceScales.Length != expectedScaleCount)
        {
            throw new OptimizerException("Q8 moment code or scale length does not match its logical shape.");
        }

        byte[] codes = OptimizerArrayAllocation.Allocate<byte>(descriptor.Shape.ElementCount, "moment code");
        float[] scales = OptimizerArrayAllocation.Allocate<float>((ulong)expectedScaleCount, "moment scale");
        sourceCodes.CopyTo(codes);
        sourceScales.CopyTo(scales);
        RequireBlocks(momentKind, codes, scales);
        return new BlockwiseQ8MomentStorage(descriptor.Shape, momentKind, codes, scales);
    }

    internal static void RequireBlocks(
        OptimizerMomentKind momentKind,
        ReadOnlySpan<byte> codes,
        ReadOnlySpan<float> scales
    )
    {
        byte zeroCode =
            momentKind == OptimizerMomentKind.First
                ? OptimizerQ8Codebooks.SignedZeroCode
                : OptimizerQ8Codebooks.UnsignedZeroCode;
        int blockSize = checked((int)OptimizerMomentShape.BlockSize);
        for (int blockNumber = 0; blockNumber < scales.Length; blockNumber++)
        {
            float scale = scales[blockNumber];
            int scaleBits = BitConverter.SingleToInt32Bits(scale);
            DataTypeOperations.ValidateFinite(scale, "Q8 moment scale");
            if (scaleBits < 0)
            {
                throw new OptimizerException("Q8 moment scales must be finite, nonnegative, and positive zero.");
            }

            int start = checked(blockNumber * blockSize);
            int length = Math.Min(blockSize, codes.Length - start);
            ReadOnlySpan<byte> block = codes.Slice(start, length);
            if (scaleBits == 0)
            {
                if (block.ContainsAnyExcept(zeroCode))
                {
                    throw new OptimizerException("A zero-scale q8 block must use its canonical zero code.");
                }
            }
            else
            {
                bool hasEndpoint =
                    momentKind == OptimizerMomentKind.First
                        ? block.IndexOfAny((byte)0, byte.MaxValue) >= 0
                        : block.Contains(byte.MaxValue);
                if (!hasEndpoint)
                {
                    throw new OptimizerException("A nonzero q8 block must contain its required endpoint code.");
                }
            }
        }
    }
}

/// <summary>Private candidate buffers allocated for one cohort beta-product advance.</summary>
internal readonly record struct CohortBetaProductBuffers(float[] BetaOneProducts, float[] BetaTwoProducts);

internal sealed partial class UpdateCohortAgeState
{
    /// <summary>
    /// Checks age state for an apply and allocates two private product vectors for the engine to fill.
    /// </summary>
    internal static CohortBetaProductBuffers AllocateAdvanceProducts(
        IOptimizerCohortDimensions cohortLayout,
        OptimizerConfiguration optimizerConfiguration,
        UpdateCohortAgeState current,
        OptimizerFreezeSelection freezeSelection
    )
    {
        ArgumentNullException.ThrowIfNull(cohortLayout);
        ArgumentNullException.ThrowIfNull(optimizerConfiguration);
        ArgumentNullException.ThrowIfNull(current);
        ArgumentNullException.ThrowIfNull(freezeSelection);
        freezeSelection.RequireLayout(cohortLayout);
        int expectedLength = OptimizerArrayAllocation.RequireLength(cohortLayout.CohortCount, "cohort product");
        if (current.FirstBetaProduct.Length != expectedLength || current.SecondBetaProduct.Length != expectedLength)
        {
            throw new OptimizerException("Cohort product length does not match OPT-AGE-001.");
        }

        if (current.UpdateCount == ulong.MaxValue)
        {
            throw new OptimizerException("Update-count overflow would exceed uint64.");
        }

        return new CohortBetaProductBuffers(
            OptimizerArrayAllocation.Allocate<float>(cohortLayout.CohortCount, "first-beta product candidate"),
            OptimizerArrayAllocation.Allocate<float>(cohortLayout.CohortCount, "second-beta product candidate")
        );
    }

    internal static UpdateCohortAgeState CreateAuthenticated(
        ulong cohortCount,
        ReadOnlySpan<float> sourceFirstBetaProduct,
        ReadOnlySpan<float> sourceSecondBetaProduct,
        ulong updateCount
    )
    {
        int expectedLength = OptimizerArrayAllocation.RequireLength(cohortCount, "cohort product");
        if (sourceFirstBetaProduct.Length != expectedLength || sourceSecondBetaProduct.Length != expectedLength)
        {
            throw new OptimizerException("Cohort product length does not match OPT-AGE-001.");
        }

        float[] first = CaptureProduct(sourceFirstBetaProduct, "first-beta product");
        float[] second = CaptureProduct(sourceSecondBetaProduct, "second-beta product");
        return new UpdateCohortAgeState(first, second, updateCount);
    }

    private static float[] CaptureProduct(ReadOnlySpan<float> source, string role)
    {
        float[] captured = OptimizerArrayAllocation.Allocate<float>((ulong)source.Length, role);
        source.CopyTo(captured);
        RequireProduct(captured);
        return captured;
    }

    internal static void RequireProduct(ReadOnlySpan<float> values)
    {
        foreach (float value in values)
        {
            int bits = BitConverter.SingleToInt32Bits(value);
            DataTypeOperations.ValidateFinite(value, "Cohort beta product");
            if (value < 0.0F || value > 1.0F || bits == int.MinValue)
            {
                throw new OptimizerException("Cohort products must be finite positive-zero values in [0,1].");
            }
        }
    }
}
