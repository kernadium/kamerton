using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;

namespace Kamerton.Educational.Kernels.NumericKernel;

/// <summary>Compile-time storage semantics for one monomorphic numerical kernel.</summary>
internal interface INumericKernelStorage<TStorage>
    where TStorage : unmanaged
{
    static abstract ElementDType ElementDType { get; }

    static abstract float Load(TStorage value, string role);

    static abstract TStorage Store(float value, string role);
}

/// <summary>NUMERICS-001 fp32 round-in and round-out behavior.</summary>
internal readonly struct Binary32KernelStorage : INumericKernelStorage<float>
{
    public static ElementDType ElementDType => ElementDType.Binary32;

    public static float Load(float value, string role)
    {
        DataTypeOperations.ValidateFinite(value, role);
        return value;
    }

    public static float Store(float value, string role)
    {
        DataTypeOperations.ValidateFinite(value, role);
        return value;
    }
}

/// <summary>NUMERICS-001 bf16 storage with fp32 evaluation and exact RNE stores.</summary>
internal readonly struct BFloat16KernelStorage : INumericKernelStorage<BFloat16>
{
    // Contract: IEEE-754 bfloat16 discards exactly sixteen binary32 low bits. The halfway
    // value and mask therefore change only with the persisted bf16 representation.
    private const uint DiscardedBitMask = 0x0000_FFFF;
    private const uint Halfway = 0x0000_8000;

    public static ElementDType ElementDType => ElementDType.BFloat16;

    public static float Load(BFloat16 value, string role)
    {
        ushort bits = BitConverter.BFloat16ToUInt16Bits(value);
        DataTypeOperations.ValidateFiniteBFloat16Bits(bits, role);
        return BitConverter.UInt32BitsToSingle((uint)bits << 16);
    }

    public static BFloat16 Store(float value, string role)
    {
        DataTypeOperations.ValidateFinite(value, role);
        uint sourceBits = BitConverter.SingleToUInt32Bits(value);
        uint destinationBits = sourceBits >> 16;
        uint discardedBits = sourceBits & DiscardedBitMask;
        if (discardedBits > Halfway || (discardedBits == Halfway && (destinationBits & 1U) != 0U))
        {
            destinationBits++;
        }

        ushort storedBits = checked((ushort)destinationBits);
        DataTypeOperations.ValidateFiniteBFloat16Bits(storedBits, role);
        return BitConverter.UInt16BitsToBFloat16(storedBits);
    }
}
