using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using Kamerton.Contracts.Semantics;

namespace Kamerton.DataTypes;

/// <summary>Family-shared backend-free implementations of the ARCH-001 dtypes facade.</summary>
internal static class DataTypeOperations
{
    internal static float ConvertScalarToBinary32(double value)
    {
        ValidateFinite(value, "Scalar-conversion source");
        uint resultBits = ScalarConversionArithmetic.ToBinary32Bits(value);
        ValidateFiniteBinary32Bits(resultBits, "Scalar-conversion result");
        return BitConverter.UInt32BitsToSingle(resultBits);
    }

    // Optimized at its first call: both .NET engines round every stored BF16 element through it, and tiered
    // compilation kept it unoptimized for seconds in a fresh process.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static BFloat16 ConvertScalarToBFloat16(double value)
    {
        ValidateFinite(value, "Scalar-conversion source");
        ushort resultBits = ScalarConversionArithmetic.ToBFloat16Bits(value);
        ValidateFiniteBFloat16Bits(resultBits, "Scalar-conversion result");
        return BitConverter.UInt16BitsToBFloat16(resultBits);
    }

    internal static void ValidateFinite(double value, string role)
    {
        if (!double.IsFinite(value))
        {
            throw NonFinite(role);
        }
    }

    internal static void ValidateFinite(float value, string role)
    {
        if (!float.IsFinite(value))
        {
            throw NonFinite(role);
        }
    }

    internal static void ValidateFinite(BFloat16 value, string role)
    {
        ValidateFiniteBFloat16Bits(BitConverter.BFloat16ToUInt16Bits(value), role);
    }

    internal static void ValidateFiniteBinary32Bits(uint value, string role)
    {
        const uint Binary32ExponentMask = 0x7F80_0000;
        if ((value & Binary32ExponentMask) == Binary32ExponentMask)
        {
            throw NonFinite(role);
        }
    }

    internal static void ValidateFiniteBFloat16Bits(ushort value, string role)
    {
        const ushort BFloat16ExponentMask = 0x7F80;
        if ((value & BFloat16ExponentMask) == BFloat16ExponentMask)
        {
            throw NonFinite(role);
        }
    }

    internal static DataTypeTensorConversionResult ConvertTensor(
        double[] sourceStorage,
        TensorViewDescriptor sourceDescriptor,
        ElementDType destinationDType
    )
    {
        RequireTensorSource(sourceStorage, sourceDescriptor);
        return destinationDType switch
        {
            ElementDType.Binary32 => ConvertTensor<float, Binary32Destination>(sourceStorage, sourceDescriptor),
            ElementDType.BFloat16 => ConvertTensor<BFloat16, BFloat16Destination>(sourceStorage, sourceDescriptor),
            _ => throw new DataTypeConversionException("Tensor conversion admits only fp64-to-fp32 or fp64-to-bf16."),
        };
    }

    private static DataTypeTensorConversionResult ConvertTensor<TDestination, TSemantics>(
        double[] sourceStorage,
        TensorViewDescriptor sourceDescriptor
    )
        where TDestination : unmanaged
        where TSemantics : struct, ITensorDestination<TDestination>
    {
        TDestination[] destinationStorage = Allocate<TDestination>(sourceDescriptor.Shape.ElementCount);
        Span<ulong> logicalIndices = stackalloc ulong[sourceDescriptor.Shape.Rank];
        logicalIndices.Clear();
        for (int destinationIndex = 0; destinationIndex < destinationStorage.Length; destinationIndex++)
        {
            int sourceIndex = GetStorageIndex(sourceDescriptor, logicalIndices);
            destinationStorage[destinationIndex] = TSemantics.Convert(sourceStorage[sourceIndex]);
            AdvanceLogicalIndices(logicalIndices, sourceDescriptor.Shape);
        }

        TensorViewDescriptor destinationDescriptor = TensorViewDescriptor.CreateContiguous(
            sourceDescriptor.Shape,
            checked((ulong)destinationStorage.LongLength),
            StorageIdentity.ForOwner(destinationStorage),
            TSemantics.ElementDType
        );
        return new DataTypeTensorConversionResult(destinationStorage, destinationDescriptor);
    }

    private static void RequireTensorSource(double[]? sourceStorage, TensorViewDescriptor? sourceDescriptor)
    {
        if (sourceStorage is null)
        {
            throw new DataTypeConversionException("Tensor-conversion source storage is missing.");
        }

        if (sourceDescriptor is null)
        {
            throw new DataTypeConversionException("Tensor-conversion source descriptor is missing.");
        }

        if (
            sourceDescriptor.ElementDType != ElementDType.Binary64
            || sourceDescriptor.StorageExtentElements != checked((ulong)sourceStorage.LongLength)
            || sourceDescriptor.StorageIdentity != StorageIdentity.ForOwner(sourceStorage)
        )
        {
            throw new DataTypeConversionException(
                "Tensor-conversion source must bind the exact complete fp64 allocation."
            );
        }
    }

    private static TElement[] Allocate<TElement>(ulong elementCount)
        where TElement : unmanaged
    {
        if (elementCount > checked((ulong)Array.MaxLength))
        {
            throw new DataTypeConversionException("Tensor-conversion destination exceeds the CLR array limit.");
        }

        try
        {
            return new TElement[checked((int)elementCount)];
        }
        catch (OutOfMemoryException error)
        {
            throw new DataTypeConversionException("Tensor-conversion destination allocation failed.", error);
        }
    }

    private static int GetStorageIndex(TensorViewDescriptor descriptor, ReadOnlySpan<ulong> logicalIndices)
    {
        try
        {
            ulong address = descriptor.StorageOffsetElements;
            for (int axis = 0; axis < logicalIndices.Length; axis++)
            {
                address = checked(address + checked(logicalIndices[axis] * descriptor.StridesElements[axis]));
            }

            return checked((int)address);
        }
        catch (OverflowException error)
        {
            throw new DataTypeConversionException(
                "Tensor-conversion source address overflows checked arithmetic.",
                error
            );
        }
    }

    private static void AdvanceLogicalIndices(Span<ulong> logicalIndices, TensorShape shape)
    {
        for (int axis = logicalIndices.Length - 1; axis >= 0; axis--)
        {
            logicalIndices[axis]++;
            if (logicalIndices[axis] < shape[axis])
            {
                return;
            }

            logicalIndices[axis] = 0;
        }
    }

    private static NonFiniteException NonFinite(string role)
    {
        return new NonFiniteException($"{role} must be finite.");
    }

    private interface ITensorDestination<TDestination>
        where TDestination : unmanaged
    {
        static abstract ElementDType ElementDType { get; }

        static abstract TDestination Convert(double value);
    }

    private readonly struct Binary32Destination : ITensorDestination<float>
    {
        static ElementDType ITensorDestination<float>.ElementDType => ElementDType.Binary32;

        static float ITensorDestination<float>.Convert(double value)
        {
            return ConvertScalarToBinary32(value);
        }
    }

    private readonly struct BFloat16Destination : ITensorDestination<BFloat16>
    {
        static ElementDType ITensorDestination<BFloat16>.ElementDType => ElementDType.BFloat16;

        static BFloat16 ITensorDestination<BFloat16>.Convert(double value)
        {
            return ConvertScalarToBFloat16(value);
        }
    }
}

/// <summary>Fresh nonaliasing result of one family-shared tensor conversion.</summary>
internal sealed class DataTypeTensorConversionResult
{
    private readonly Array storage;

    internal DataTypeTensorConversionResult(Array storage, TensorViewDescriptor descriptor)
    {
        this.storage = storage ?? throw new ArgumentNullException(nameof(storage));
        Descriptor = descriptor ?? throw new ArgumentNullException(nameof(descriptor));
    }

    internal TensorViewDescriptor Descriptor { get; }

    internal TElement[] GetStorage<TElement>()
        where TElement : unmanaged
    {
        return storage.GetType() == typeof(TElement[])
            ? (TElement[])storage
            : throw new DataTypeConversionException(
                "Requested result storage type does not match the converted dtype."
            );
    }
}

/// <summary>Reports a dtype operation outside its closed backend-free contract.</summary>
internal sealed class DataTypeConversionException : Exception
{
    internal DataTypeConversionException(string message, Exception? innerException = null)
        : base(message, innerException) { }
}

/// <summary>Direct IEEE-754 arithmetic independently exercised by the shared KAT rows.</summary>
internal static class ScalarConversionArithmetic
{
    // Contract constants: IEEE-754 binary64, binary32, and bfloat16 field layouts. Changing any
    // value changes the direct-RNE route and therefore requires a new conversion KAT asset.
    private const ulong Binary64FractionMask = (1UL << 52) - 1;
    private const int Binary64ExponentBias = 1023;
    private const int Binary64ExponentMaximum = 0x7FF;

    private const uint Binary32Sign = 0x8000_0000;
    private const uint Binary32Infinity = 0x7F80_0000;
    private const uint Binary32FractionMask = 0x007F_FFFF;
    private const uint Binary32CanonicalNaN = 0x7FC0_0000;
    private const int Binary32ExponentBias = 127;
    private const int Binary32MinimumNormalExponent = -126;
    private const int Binary32MaximumNormalExponent = 127;
    private const int Binary32HalfMinimumSubnormalExponent = -150;
    private const int Binary32NormalSignificandShift = 29;
    private const int Binary32SubnormalShiftOffset = 97;
    private const ulong Binary32HiddenBit = 1UL << 23;
    private const ulong Binary32SignificandOverflow = 1UL << 24;

    private const ushort BFloat16Sign = 0x8000;
    private const ushort BFloat16Infinity = 0x7F80;
    private const ushort BFloat16FractionMask = 0x007F;
    private const ushort BFloat16CanonicalNaN = 0x7FC0;
    private const int BFloat16ExponentBias = 127;
    private const int BFloat16MinimumNormalExponent = -126;
    private const int BFloat16MaximumNormalExponent = 127;
    private const int BFloat16HalfMinimumSubnormalExponent = -134;
    private const int BFloat16NormalSignificandShift = 45;
    private const int BFloat16SubnormalShiftOffset = 81;
    private const ulong BFloat16HiddenBit = 1UL << 7;
    private const ulong BFloat16SignificandOverflow = 1UL << 8;

    internal static uint ToBinary32Bits(double value)
    {
        ulong sourceBits = BitConverter.DoubleToUInt64Bits(value);
        uint sign = (uint)(sourceBits >> 32) & Binary32Sign;
        int exponent = (int)((sourceBits >> 52) & Binary64ExponentMaximum);
        ulong fraction = sourceBits & Binary64FractionMask;

        return exponent switch
        {
            Binary64ExponentMaximum => sign | (fraction == 0 ? Binary32Infinity : Binary32CanonicalNaN),
            0 => sign,
            _ => RoundFiniteToBinary32(sign, exponent - Binary64ExponentBias, fraction),
        };
    }

    // Optimized at its first call, with its rounding steps inlined: it is the bit-level rounding behind every
    // stored BF16 element, and tiered compilation kept it unoptimized for seconds in a fresh process.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static ushort ToBFloat16Bits(double value)
    {
        ulong sourceBits = BitConverter.DoubleToUInt64Bits(value);
        ushort sign = (ushort)((sourceBits >> 48) & BFloat16Sign);
        int exponent = (int)((sourceBits >> 52) & Binary64ExponentMaximum);
        ulong fraction = sourceBits & Binary64FractionMask;

        return exponent switch
        {
            Binary64ExponentMaximum => (ushort)(sign | (fraction == 0 ? BFloat16Infinity : BFloat16CanonicalNaN)),
            0 => sign,
            _ => RoundFiniteToBFloat16(sign, exponent - Binary64ExponentBias, fraction),
        };
    }

    private static uint RoundFiniteToBinary32(uint sign, int unbiasedExponent, ulong fraction)
    {
        ulong significand = (1UL << 52) | fraction;
        if (unbiasedExponent > Binary32MaximumNormalExponent)
        {
            return sign | Binary32Infinity;
        }

        if (unbiasedExponent < Binary32MinimumNormalExponent)
        {
            if (unbiasedExponent < Binary32HalfMinimumSubnormalExponent)
            {
                return sign;
            }

            int shift = -unbiasedExponent - Binary32SubnormalShiftOffset;
            return sign | (uint)RoundUnsignedRightToNearestEven(significand, shift);
        }

        ulong roundedSignificand = RoundUnsignedRightToNearestEven(significand, Binary32NormalSignificandShift);
        if (roundedSignificand == Binary32SignificandOverflow)
        {
            unbiasedExponent++;
            roundedSignificand = Binary32HiddenBit;
            if (unbiasedExponent > Binary32MaximumNormalExponent)
            {
                return sign | Binary32Infinity;
            }
        }

        uint storedExponent = (uint)(unbiasedExponent + Binary32ExponentBias) << 23;
        return sign | storedExponent | ((uint)roundedSignificand & Binary32FractionMask);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ushort RoundFiniteToBFloat16(ushort sign, int unbiasedExponent, ulong fraction)
    {
        ulong significand = (1UL << 52) | fraction;
        if (unbiasedExponent > BFloat16MaximumNormalExponent)
        {
            return (ushort)(sign | BFloat16Infinity);
        }

        if (unbiasedExponent < BFloat16MinimumNormalExponent)
        {
            if (unbiasedExponent < BFloat16HalfMinimumSubnormalExponent)
            {
                return sign;
            }

            int shift = -unbiasedExponent - BFloat16SubnormalShiftOffset;
            return (ushort)(sign | RoundUnsignedRightToNearestEven(significand, shift));
        }

        ulong roundedSignificand = RoundUnsignedRightToNearestEven(significand, BFloat16NormalSignificandShift);
        if (roundedSignificand == BFloat16SignificandOverflow)
        {
            unbiasedExponent++;
            roundedSignificand = BFloat16HiddenBit;
            if (unbiasedExponent > BFloat16MaximumNormalExponent)
            {
                return (ushort)(sign | BFloat16Infinity);
            }
        }

        ushort storedExponent = (ushort)((unbiasedExponent + BFloat16ExponentBias) << 7);
        ushort storedFraction = (ushort)(roundedSignificand & BFloat16FractionMask);
        return (ushort)(sign | storedExponent | storedFraction);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ulong RoundUnsignedRightToNearestEven(ulong value, int shift)
    {
        ulong divisor = 1UL << shift;
        ulong quotient = value / divisor;
        ulong remainder = value % divisor;
        ulong halfway = divisor >> 1;
        return remainder > halfway || (remainder == halfway && (quotient & 1) != 0) ? quotient + 1 : quotient;
    }
}
