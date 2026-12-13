using System;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>The hardware-supported fp32 width of the dotnet_optimized SIMD route.</summary>
/// <remarks>
/// Hot members request inlining so optimized callers can keep vectors in registers and fold the hardware-width
/// branch. The runtime decides whether to inline; instruction count and register placement depend on the JIT and
/// target, not on the attribute alone.
/// </remarks>
[DebuggerDisplay("Active register: {DebuggerDescription,nq}; inactive register is zero")]
internal readonly struct SimdFloatVector
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal SimdFloatVector(float value)
    {
        Wide = UseWide ? Vector512.Create(value) : default;
        Portable = UseWide ? default : new Vector<float>(value);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal SimdFloatVector(ReadOnlySpan<float> values)
    {
        Wide = UseWide ? Vector512.Create(values) : default;
        Portable = UseWide ? default : new Vector<float>(values);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal SimdFloatVector(Vector512<float> value)
    {
        Wide = value;
        Portable = default;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal SimdFloatVector(Vector<float> value)
    {
        Wide = default;
        Portable = value;
    }

    // Query the runtime directly so an optimizing JIT can fold the hardware choice, rather than loading a cached
    // static field whose value is available only after type initialization.
    internal static bool UseWide => Vector512.IsHardwareAccelerated;

    internal static int Count => UseWide ? Vector512<float>.Count : Vector<float>.Count;

    internal static SimdFloatVector Zero => default;

    // Debugger provenance: this runtime query selects the meaningful register below.
    internal string DebuggerDescription => UseWide ? $"Vector512<float> {Wide}" : $"Vector<float> {Portable}";

    // Exactly one register is active; the other is inert zero storage, not a second computation.
    internal Vector512<float> Wide { get; }

    internal Vector<float> Portable { get; }

    // One lane at a time only: indexing the lanes in a loop stores the whole register to the stack for every lane,
    // which makes a kernel's speed depend on where its stack frame sits. Reductions use AddLanesInOrder and
    // MaxLanesInOrder instead.
    internal float this[int lane]
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => UseWide ? Wide[lane] : Portable[lane];
    }

    /// <summary>Adds every lane to <paramref name="sum"/>, lane 0 first, taking each lane from the register.</summary>
    /// <remarks>The same additions in the same order as a loop over the lanes: bit for bit the same.</remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal float AddLanesInOrder(float sum)
    {
        if (UseWide)
        {
            return AddLanesInOrder(sum, Wide);
        }
        if (Vector<float>.Count == Vector512<float>.Count)
        {
            return AddLanesInOrder(sum, Portable.AsVector512());
        }
        if (Vector<float>.Count == Vector256<float>.Count)
        {
            return AddLanesInOrder(sum, Portable.AsVector256());
        }
        if (Vector<float>.Count == Vector128<float>.Count)
        {
            return AddLanesInOrder(sum, Portable.AsVector128());
        }
        for (int lane = 0; lane < Vector<float>.Count; lane++)
        {
            sum += Portable[lane];
        }
        return sum;
    }

    /// <summary>The largest lane: lane 0, then MathF.Max with each later lane in order, from the register.</summary>
    /// <remarks>The same comparisons in the same order as a loop over the lanes: bit for bit the same.</remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal float MaxLanesInOrder()
    {
        if (UseWide)
        {
            return MaxLanesInOrder(Wide);
        }
        if (Vector<float>.Count == Vector512<float>.Count)
        {
            return MaxLanesInOrder(Portable.AsVector512());
        }
        if (Vector<float>.Count == Vector256<float>.Count)
        {
            return MaxLanesInOrder(Portable.AsVector256());
        }
        if (Vector<float>.Count == Vector128<float>.Count)
        {
            return MaxLanesInOrder(Portable.AsVector128());
        }
        float maximum = Portable[0];
        for (int lane = 1; lane < Vector<float>.Count; lane++)
        {
            maximum = MathF.Max(maximum, Portable[lane]);
        }
        return maximum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float AddLanesInOrder(float sum, Vector512<float> lanes) =>
        AddLanesInOrder(AddLanesInOrder(sum, lanes.GetLower()), lanes.GetUpper());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float AddLanesInOrder(float sum, Vector256<float> lanes) =>
        AddLanesInOrder(AddLanesInOrder(sum, lanes.GetLower()), lanes.GetUpper());

    // Constant lane numbers let the JIT take each lane with a register shuffle.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float AddLanesInOrder(float sum, Vector128<float> lanes)
    {
        sum += lanes.ToScalar();
        sum += lanes.GetElement(1);
        sum += lanes.GetElement(2);
        return sum + lanes.GetElement(3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float MaxLanesInOrder(Vector512<float> lanes) =>
        MaxOfLanes(MaxLanesInOrder(lanes.GetLower()), lanes.GetUpper());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float MaxLanesInOrder(Vector256<float> lanes) =>
        MaxOfLanes(MaxLanesInOrder(lanes.GetLower()), lanes.GetUpper());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float MaxLanesInOrder(Vector128<float> lanes)
    {
        float maximum = MathF.Max(lanes.ToScalar(), lanes.GetElement(1));
        maximum = MathF.Max(maximum, lanes.GetElement(2));
        return MathF.Max(maximum, lanes.GetElement(3));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float MaxOfLanes(float maximum, Vector256<float> lanes) =>
        MaxOfLanes(MaxOfLanes(maximum, lanes.GetLower()), lanes.GetUpper());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float MaxOfLanes(float maximum, Vector128<float> lanes)
    {
        maximum = MathF.Max(maximum, lanes.ToScalar());
        maximum = MathF.Max(maximum, lanes.GetElement(1));
        maximum = MathF.Max(maximum, lanes.GetElement(2));
        return MathF.Max(maximum, lanes.GetElement(3));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static SimdFloatVector operator +(SimdFloatVector left, SimdFloatVector right)
    {
        return UseWide ? new(left.Wide + right.Wide) : new(left.Portable + right.Portable);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static SimdFloatVector operator -(SimdFloatVector left, SimdFloatVector right)
    {
        return UseWide ? new(left.Wide - right.Wide) : new(left.Portable - right.Portable);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static SimdFloatVector operator *(SimdFloatVector left, SimdFloatVector right)
    {
        return UseWide ? new(left.Wide * right.Wide) : new(left.Portable * right.Portable);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static SimdFloatVector operator /(SimdFloatVector left, SimdFloatVector right)
    {
        return UseWide ? new(left.Wide / right.Wide) : new(left.Portable / right.Portable);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static SimdFloatVector FusedMultiplyAdd(
        SimdFloatVector left,
        SimdFloatVector right,
        SimdFloatVector addend
    )
    {
        // Uses exact IEEE-754 FusedMultiplyAdd (never MultiplyAddEstimate, whose fusing depends on the host).
        return UseWide
            ? new(Vector512.FusedMultiplyAdd(left.Wide, right.Wide, addend.Wide))
            : new(Vector.FusedMultiplyAdd(left.Portable, right.Portable, addend.Portable));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static SimdFloatVector Max(SimdFloatVector left, SimdFloatVector right)
    {
        return UseWide ? new(Vector512.Max(left.Wide, right.Wide)) : new(Vector.Max(left.Portable, right.Portable));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal void CopyTo(Span<float> destination)
    {
        if (UseWide)
        {
            Wide.CopyTo(destination);
        }
        else
        {
            Portable.CopyTo(destination);
        }
    }
}
