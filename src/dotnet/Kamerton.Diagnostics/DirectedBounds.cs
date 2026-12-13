using System;
using System.Numerics;

namespace Kamerton.Diagnostics;

/// <summary>Finite binary64 bounds rounded outward against exact dyadic integers.</summary>
internal static class DirectedBounds
{
    internal static double Product(double left, double right)
    {
        RequireNonnegative(left);
        RequireNonnegative(right);
        if (left == 0 || right == 0)
        {
            return 0;
        }
        ExactDyadic exactLeft = ExactDyadic.From(left);
        ExactDyadic exactRight = ExactDyadic.From(right);
        // Outward product: the least binary64 value not below the exact dyadic left × right.
        return Cover(
            left * right,
            new ExactDyadic(exactLeft.Integer * exactRight.Integer, exactLeft.Exponent + exactRight.Exponent)
        );
    }

    internal static double Sum(double left, double right)
    {
        RequireNonnegative(left);
        RequireNonnegative(right);
        return Cover(left + right, ExactDyadic.Add(ExactDyadic.From(left), ExactDyadic.From(right)));
    }

    internal static double Norm2(ReadOnlySpan<double> values)
    {
        ExactDyadic squared = SquaredNorm(values);
        if (squared.Integer.IsZero)
        {
            return 0;
        }
        // Norm = sqrt(sum(value²)); exact dyadic squares avoid reduction rounding.
        // Derived: binary64 has 53 significand bits; one guard bit gives the 54-bit estimate.
        int shift = checked((int)squared.Integer.GetBitLength()) - 54;
        int exponent = squared.Exponent + shift;
        if ((exponent & 1) != 0)
        {
            shift--;
            exponent--;
        }
        BigInteger top = shift >= 0 ? squared.Integer >> shift : squared.Integer << -shift;
        double candidate = Math.ScaleB(Math.Sqrt((double)top), exponent / 2);
        RequireNonnegative(candidate);
        while (!SquareCovers(candidate, squared))
        {
            candidate = Math.BitIncrement(candidate);
            RequireNonnegative(candidate);
        }
        // Remove estimation slack: retain the first representable value covering the exact sum of squares.
        while (candidate > 0 && SquareCovers(Math.BitDecrement(candidate), squared))
        {
            candidate = Math.BitDecrement(candidate);
        }
        return candidate;
    }

    internal static bool Norm2IsCovered(double limit, ReadOnlySpan<double> values)
    {
        RequireNonnegative(limit);
        return SquareCovers(limit, SquaredNorm(values));
    }

    internal static void RequireNonnegative(double value)
    {
        if (!double.IsFinite(value) || value < 0)
        {
            throw new ArgumentException("Comparison bounds must remain finite and nonnegative.");
        }
    }

    private static double Cover(double candidate, ExactDyadic exact)
    {
        RequireNonnegative(candidate);
        while (!ExactDyadic.Covers(ExactDyadic.From(candidate), exact))
        {
            candidate = Math.BitIncrement(candidate);
            RequireNonnegative(candidate);
        }
        return candidate;
    }

    private static ExactDyadic SquaredNorm(ReadOnlySpan<double> values)
    {
        if (values.IsEmpty)
        {
            throw new ArgumentException("Comparison norms require a nonempty tensor.");
        }
        ExactDyadic total = new(BigInteger.Zero, 0);
        foreach (double value in values)
        {
            if (!double.IsFinite(value))
            {
                throw new ArgumentException("Comparison norms require finite tensor values.");
            }
            ExactDyadic item = ExactDyadic.From(Math.Abs(value));
            total = ExactDyadic.Add(total, new ExactDyadic(item.Integer * item.Integer, 2 * item.Exponent));
        }
        return total;
    }

    private static bool SquareCovers(double candidate, ExactDyadic squared)
    {
        ExactDyadic item = ExactDyadic.From(candidate);
        return ExactDyadic.Covers(new ExactDyadic(item.Integer * item.Integer, 2 * item.Exponent), squared);
    }
}

/// <summary>Exact nonnegative dyadic quantity; exponent records the binary scale, including subnormal values.</summary>
internal readonly record struct ExactDyadic(BigInteger Integer, int Exponent)
{
    internal double ToNearest()
    {
        int shift = Math.Max(checked((int)Integer.GetBitLength()) - 53, -1074 - Exponent);
        BigInteger rounded = Integer;
        if (shift > 0)
        {
            rounded >>= shift;
            BigInteger remainder = Integer - (rounded << shift);
            BigInteger midpoint = BigInteger.One << (shift - 1);
            if (remainder > midpoint || remainder == midpoint && !rounded.IsEven)
            {
                rounded++;
            }
        }
        else
        {
            rounded <<= -shift;
        }
        return Math.ScaleB((double)rounded, Exponent + shift);
    }

    internal static ExactDyadic From(double value)
    {
        ulong bits = BitConverter.DoubleToUInt64Bits(value);
        ulong fraction = bits & 0x000f_ffff_ffff_ffff;
        int exponent = (int)((bits >> 52) & 0x7ff);
        return exponent == 0
            ? new ExactDyadic(fraction, -1074)
            : new ExactDyadic(fraction | 0x0010_0000_0000_0000, exponent - 1075);
    }

    internal static ExactDyadic Add(ExactDyadic left, ExactDyadic right)
    {
        if (left.Integer.IsZero)
        {
            return right;
        }
        int exponent = Math.Min(left.Exponent, right.Exponent);
        return new ExactDyadic(
            (left.Integer << (left.Exponent - exponent)) + (right.Integer << (right.Exponent - exponent)),
            exponent
        );
    }

    internal static bool Covers(ExactDyadic left, ExactDyadic right)
    {
        return left.Exponent >= right.Exponent
            ? (left.Integer << (left.Exponent - right.Exponent)) >= right.Integer
            : left.Integer >= (right.Integer << (right.Exponent - left.Exponent));
    }
}
