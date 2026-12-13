using System;
using System.Runtime.CompilerServices;

namespace Kamerton.DataTypes;

/// <summary>Shared finite binary32 primitives; each named call retains its noncontracting RNE boundary.</summary>
internal static class Binary32Arithmetic
{
    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static float Add(float left, float right, string role)
    {
        float result = left + right;
        DataTypeOperations.ValidateFinite(result, role);
        return result;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static float Subtract(float left, float right, string role)
    {
        float result = left - right;
        DataTypeOperations.ValidateFinite(result, role);
        return result;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static float Multiply(float left, float right, string role)
    {
        float result = left * right;
        DataTypeOperations.ValidateFinite(result, role);
        return result;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static float Divide(float numerator, float denominator, string role)
    {
        float result = numerator / denominator;
        DataTypeOperations.ValidateFinite(result, role);
        return result;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static float SquareRoot(float value, string role)
    {
        float result = MathF.Sqrt(value);
        DataTypeOperations.ValidateFinite(result, role);
        return result;
    }
}
