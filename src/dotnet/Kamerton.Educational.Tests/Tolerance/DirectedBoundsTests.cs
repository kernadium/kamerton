using System;
using System.Numerics;
using Kamerton.Diagnostics;
using Xunit;

namespace Kamerton.Educational.Tests.Tolerance;

/// <summary>Directed binary64 cases cross-check the selected canonical exact-dyadic predicate.</summary>
public sealed class DirectedBoundsTests
{
    /// <summary>
    /// Rounds exact retained fractions once, rather than truncating a wide integer before binary scaling.
    /// </summary>
    [Fact]
    public void ShouldRoundDyadicNearestEvenWhenWideFractionRetainsLowBits()
    {
        // Given: an authenticated bf16 gate fraction and exact halfway significands
        ExactDyadic fraction = new(new BigInteger(468600352587188005UL), -64);
        BigInteger unit = BigInteger.One << 53;

        // When: exact integers are rounded directly to binary64
        double observed = fraction.ToNearest();

        // Then: retained bytes agree and both even-tie directions remain exact
        Assert.Equal(0.02540287601512513, observed);
        Assert.Equal(1, new ExactDyadic(unit + 1, -53).ToNearest());
        Assert.Equal(Math.BitIncrement(Math.BitIncrement(1)), new ExactDyadic(unit + 3, -53).ToNearest());
        Assert.Equal(0, new ExactDyadic(BigInteger.One, -1075).ToNearest());
        Assert.Equal(2 * double.Epsilon, new ExactDyadic(new BigInteger(3), -1075).ToNearest());
    }

    /// <summary>Rounds a product outward only when its nearest binary64 result underbounds the exact product.</summary>
    [Fact]
    public void ShouldRoundProductOutwardWhenExactPositiveProductFallsAboveNearestValue()
    {
        // Given: two exact values one binary64 quantum above one
        double value = Math.BitIncrement(1);

        // When: the selected predicate multiplies them
        double observed = DirectedBounds.Product(value, value);

        // Then: the exact residual square demands one quantum above ordinary multiplication
        Assert.Equal(Math.BitIncrement(value * value), observed);
        Assert.Equal(6, DirectedBounds.Product(2, 3));
    }

    /// <summary>Preserves tiny positive contributions instead of silently rounding them to zero.</summary>
    [Fact]
    public void ShouldRetainSubnormalContributionWhenSumOrProductUnderflowsNearestRounding()
    {
        // Given: the smallest positive binary64 input
        double tiny = double.Epsilon;

        // When: exact positive contributions lie below ordinary rounding precision
        double sum = DirectedBounds.Sum(1, tiny);
        double product = DirectedBounds.Product(tiny, 0.5);

        // Then: both bounds round outward and an actual zero still remains zero
        Assert.Equal(Math.BitIncrement(1), sum);
        Assert.Equal(tiny, product);
        Assert.Equal(0, DirectedBounds.Product(0, double.MaxValue));
    }

    /// <summary>
    /// Uses exact squares at the boundary rather than a rounded norm which could admit an underbound.
    /// </summary>
    [Fact]
    public void ShouldRejectUnderboundWhenRoundedNormWouldHideSmallNonzeroCoordinate()
    {
        // Given: a unit coordinate and a small but nonzero second coordinate
        double[] values = [1, Math.ScaleB(1, -27)];

        // When: norm and coverage use the full exact dyadic sum of squares
        double norm = DirectedBounds.Norm2(values);

        // Then: one is insufficient, while its immediate successor covers the exact norm
        Assert.Equal(Math.BitIncrement(1), norm);
        Assert.False(DirectedBounds.Norm2IsCovered(1, values));
        Assert.True(DirectedBounds.Norm2IsCovered(norm, values));
    }

    /// <summary>Handles subnormal norms without flushing values or overflowing squared intermediates.</summary>
    [Fact]
    public void ShouldBoundTinyAndLargeNormsWhenOrdinarySquaredSumLosesRange()
    {
        // Given: vectors at both extremes of finite binary64
        double[] tiny = [double.Epsilon, double.Epsilon];
        double[] large = [double.MaxValue / 2, double.MaxValue / 2];

        // When: a scaled estimate is checked against exact integer squares
        double tinyNorm = DirectedBounds.Norm2(tiny);
        double largeNorm = DirectedBounds.Norm2(large);

        // Then: both finite bounds cover the exact norm, and the previous value does not
        Assert.Equal(2 * double.Epsilon, tinyNorm);
        Assert.True(DirectedBounds.Norm2IsCovered(largeNorm, large));
        Assert.False(DirectedBounds.Norm2IsCovered(Math.BitDecrement(largeNorm), large));
        Assert.Equal(5, DirectedBounds.Norm2([3, 4]));
    }

    /// <summary>Refuses unbounded or malformed inputs rather than fabricating a finite limit.</summary>
    [Fact]
    public void ShouldRejectNonfiniteOrEmptyBoundsWhenComparisonCannotRemainFinite()
    {
        // Given: inputs outside the finite nonempty comparison contract
        // When: the ordinary operation receives the supplied control.
        // Then: each boundary is an explicit refusal
        Assert.Throws<ArgumentException>(() => DirectedBounds.Product(double.MaxValue, 2));
        Assert.Throws<ArgumentException>(() => DirectedBounds.Sum(double.MaxValue, double.MaxValue));
        Assert.Throws<ArgumentException>(() => DirectedBounds.Norm2([]));
        Assert.Throws<ArgumentException>(() => DirectedBounds.Norm2([double.NaN]));
        Assert.Throws<ArgumentException>(() => DirectedBounds.Norm2([double.MaxValue, double.MaxValue]));
        Assert.Throws<ArgumentException>(() => DirectedBounds.Norm2IsCovered(-1, [1]));
    }
}
