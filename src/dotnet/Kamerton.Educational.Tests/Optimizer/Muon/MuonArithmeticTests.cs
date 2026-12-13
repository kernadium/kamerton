using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Optimizer.Muon;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Muon;

/// <summary>Independent scalar reductions check the ordered matrix implementation, not a peer engine.</summary>
public sealed class MuonArithmeticTests
{
    /// <summary>Rank-one matrices reduce NS5 to an independently evaluated scalar polynomial.</summary>
    [Theory]
    [InlineData(1, 2, 3.0F, 4.0F, Label = "wide")]
    [InlineData(2, 1, 3.0F, 4.0F, Label = "tall")]
    [InlineData(1, 2, 0.0F, 0.0F, Label = "zero")]
    [InlineData(1, 2, 1e-8F, 0.0F, Label = "below-floor")]
    [InlineData(2, 1, 2e-7F, 0.0F, Label = "above-floor")]
    [InlineData(1, 2, float.Epsilon, 0.0F, Label = "squared-norm-underflow")]
    public void ShouldMatchIndependentScalarPolynomialWhenDirectionHasOneOrientedRow(
        int rows,
        int columns,
        float first,
        float second
    )
    {
        // Given: two exact direction words and an independent binary64-product/R32 scalar oracle.
        float[] direction = [first, second];
        float[] retained = (float[])direction.Clone();
        float[] expected = RankOneOracle(first, second);
        // When: the real matrix algorithm orients and executes its five complete iterations.
        float[] actual = MuonMatrixMath.Orthogonalize(direction, rows, columns);
        // Then: every stored word agrees, including nonzero direction whose square underflows.
        Assert.Equal(
            Array.ConvertAll(expected, BitConverter.SingleToInt32Bits),
            Array.ConvertAll(actual, BitConverter.SingleToInt32Bits)
        );
        Assert.Equal(retained, direction);
        Assert.NotSame(direction, actual);
    }

    /// <summary>Active zero gradients still decay with the unadjusted shared rate.</summary>
    [Fact]
    public void ShouldUseUnadjustedDecayWhenTheMuonDirectionIsZero()
    {
        // Given: a master10 and a quarter-rate half-decay recipe; shape scaling must not affect decay.
        float[] parameter = [10.0F];
        float[] momentum = [0.0F];
        // When: an active zero-gradient update executes ordinary decay without a matrix direction.
        MuonMatrixUpdate.Apply(
            parameter,
            [0.0F],
            momentum,
            [true],
            1,
            1,
            MuonTestContext.Configuration(OptimizerVariant.MuonHybrid32, rate: 0.25, decay: 0.5)
        );
        // Then: the hand-derived exact master is10*(1-.25*.5)=8.75, not shape-adjusted decay.
        Assert.Equal(8.75F, parameter[0]);
        Assert.Equal(0, BitConverter.SingleToInt32Bits(momentum[0]));
    }

    /// <summary>Workspace allocation never aliases gradient/master/persistent momentum arrays.</summary>
    [Fact]
    public void ShouldRetainFrozenBitsWhenActiveMomentumUsesTheNewUnquantizedRecurrence()
    {
        // Given: one active and one frozen lane, with retained negative zero and a nonzero history.
        float[] parameter = [10.0F, -0.0F];
        float[] gradient = [2.0F, 5.0F];
        float[] momentum = [0.25F, -0.0F];
        // When: only the active lane executes EMA/Nesterov and the complete original-shape NS work.
        MuonMatrixUpdate.Apply(
            parameter,
            gradient,
            momentum,
            [true, false],
            1,
            2,
            MuonTestContext.Configuration(OptimizerVariant.MuonHybrid32)
        );
        // Then: hand-derived momentum1.125 is retained; frozen/input words are never workspace stores.
        Assert.Equal(1.125F, momentum[0]);
        Assert.Equal(int.MinValue, BitConverter.SingleToInt32Bits(momentum[1]));
        Assert.Equal(int.MinValue, BitConverter.SingleToInt32Bits(parameter[1]));
        Assert.Equal([2.0F, 5.0F], gradient);
    }

    private static float[] RankOneOracle(float first, float second)
    {
        if (first == 0.0F && second == 0.0F)
        {
            return [0.0F, 0.0F];
        }
        float squareFirst = (float)((double)first * first);
        float squareSecond = (float)((double)second * second);
        float norm = (float)Math.Sqrt((float)((double)squareFirst + squareSecond));
        float divisor = Math.Max(norm, BitConverter.Int32BitsToSingle(0x33d6bf95));
        float left = (float)((double)first / divisor);
        float right = (float)((double)second / divisor);
        for (int iteration = 0; iteration < 5; iteration++)
        {
            float gram = (float)((double)(float)((double)left * left) + (float)((double)right * right));
            float squared = (float)((double)gram * gram);
            float polynomial = (float)(
                (double)(float)(-4.775000095367432 * gram) + (float)(2.0315001010894775 * squared)
            );
            left = (float)((double)(float)(3.444499969482422 * left) + (float)((double)polynomial * left));
            right = (float)((double)(float)(3.444499969482422 * right) + (float)((double)polynomial * right));
        }
        return [left, right];
    }

    /// <summary>Square and rank-deficient diagonal matrices have independently scalar NS5 paths.</summary>
    [Theory]
    [InlineData(1.0F, 0.0F, Label = "rank-deficient-square")]
    [InlineData(1.0F, 1.0F, Label = "square-identity")]
    public void ShouldMatchIndependentDiagonalStoresWhenTheOrientedMatrixHasMultipleRows(float first, float second)
    {
        // Given: independent diagonal singular paths with the exact ascending FP32 squared norm.
        float squared = (float)((double)(float)((double)first * first) + (float)((double)second * second));
        float norm = (float)Math.Sqrt(squared);
        float expectedFirst = DiagonalOracle((float)((double)first / norm));
        float expectedSecond = DiagonalOracle((float)((double)second / norm));
        // When: real matrix products execute all shared indices, including off-diagonal zero stores.
        float[] actual = MuonMatrixMath.Orthogonalize([first, 0.0F, 0.0F, second], 2, 2);
        // Then: the independent scalar paths and every zero word are exact, not tolerance comparisons.
        Assert.Equal(
            Array.ConvertAll([expectedFirst, 0.0F, 0.0F, expectedSecond], BitConverter.SingleToInt32Bits),
            Array.ConvertAll(actual, BitConverter.SingleToInt32Bits)
        );
    }

    private static float DiagonalOracle(float value)
    {
        for (int iteration = 0; iteration < 5; iteration++)
        {
            float gram = (float)((double)value * value);
            float squared = (float)((double)gram * gram);
            float polynomial = (float)(
                (double)(float)(-4.775000095367432 * gram) + (float)(2.0315001010894775 * squared)
            );
            value = (float)((double)(float)(3.444499969482422 * value) + (float)((double)polynomial * value));
        }
        return value;
    }
}
