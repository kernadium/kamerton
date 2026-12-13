using System;
using System.Numerics;

namespace Kamerton.RandomNumberGeneration;

// Correctly-rounded logarithm algorithm and tables: Copyright (c) 2023-2026 Alexei Sibidanov
// and Paul Zimmermann. Used under the MIT License; the full notice is in NOTICE.

/// <summary>Evaluates the correctly rounded binary32 logarithm on its admitted domain.</summary>
/// <remarks>
/// Mechanical C# port of CORE-MATH <c>src/binary32/log/logf.c</c> at upstream commit
/// <c>269440ffe229e3f825cb029f1ba89c8cdd7244da</c>. The retained C source has SHA-256
/// <c>92c878fb172d9125fb6a20e04fb2fa84f03bc4decb4f483d74bc6d13dae26067</c>.
/// Every binary64 coefficient below is stored by its exact source bit pattern. Parentheses and
/// binary32/binary64 conversion points intentionally mirror the source; regrouping changes the law.
/// </remarks>
internal static class CoreMathBinary32Logarithm
{
    internal const string UpstreamRevision = "269440ffe229e3f825cb029f1ba89c8cdd7244da";
    internal const string UpstreamSourceSha256 = "92c878fb172d9125fb6a20e04fb2fa84f03bc4decb4f483d74bc6d13dae26067";
    internal const string PortRevision = "dotnet_core_math_logf_port_v1";

    // contract: exact CORE-MATH reciprocal table `tr`; changing a bit changes log32 results.
    private static ReadOnlySpan<ulong> ReciprocalTableBits =>
        [
            0x3FF0_0000_0000_0000UL,
            0x3FEF_81F8_2000_0000UL,
            0x3FEF_07C1_F000_0000UL,
            0x3FEE_9131_AC00_0000UL,
            0x3FEE_1E1E_1E00_0000UL,
            0x3FED_AE60_7700_0000UL,
            0x3FED_41D4_1D00_0000UL,
            0x3FEC_D856_8900_0000UL,
            0x3FEC_71C7_1C00_0000UL,
            0x3FEC_0E07_0400_0000UL,
            0x3FEB_ACF9_1500_0000UL,
            0x3FEB_4E81_B500_0000UL,
            0x3FEA_F286_BD00_0000UL,
            0x3FEA_98EF_6000_0000UL,
            0x3FEA_41A4_1A00_0000UL,
            0x3FE9_EC8E_9500_0000UL,
            0x3FE9_9999_9A00_0000UL,
            0x3FE9_48B0_FD00_0000UL,
            0x3FE8_F9C1_9000_0000UL,
            0x3FE8_ACB9_0F00_0000UL,
            0x3FE8_6186_1800_0000UL,
            0x3FE8_1818_1800_0000UL,
            0x3FE7_D05F_4100_0000UL,
            0x3FE7_8A4C_8100_0000UL,
            0x3FE7_45D1_7400_0000UL,
            0x3FE7_02E0_5C00_0000UL,
            0x3FE6_C16C_1700_0000UL,
            0x3FE6_8168_1700_0000UL,
            0x3FE6_42C8_5900_0000UL,
            0x3FE6_0581_6000_0000UL,
            0x3FE5_C988_2C00_0000UL,
            0x3FE5_8ED2_3100_0000UL,
            0x3FE5_5555_5500_0000UL,
            0x3FE5_1D07_EB00_0000UL,
            0x3FE4_E5E0_A700_0000UL,
            0x3FE4_AFD6_A000_0000UL,
            0x3FE4_7AE1_4800_0000UL,
            0x3FE4_46F8_6500_0000UL,
            0x3FE4_1414_1400_0000UL,
            0x3FE3_E22C_BD00_0000UL,
            0x3FE3_B13B_1400_0000UL,
            0x3FE3_8138_1400_0000UL,
            0x3FE3_521C_FB00_0000UL,
            0x3FE3_23E3_4A00_0000UL,
            0x3FE2_F684_BE00_0000UL,
            0x3FE2_C9FB_4E00_0000UL,
            0x3FE2_9E41_2A00_0000UL,
            0x3FE2_7350_B900_0000UL,
            0x3FE2_4924_9200_0000UL,
            0x3FE2_1FB7_8100_0000UL,
            0x3FE1_F704_7E00_0000UL,
            0x3FE1_CF06_AE00_0000UL,
            0x3FE1_A7B9_6100_0000UL,
            0x3FE1_8118_1200_0000UL,
            0x3FE1_5B1E_5F00_0000UL,
            0x3FE1_35C8_1100_0000UL,
            0x3FE1_1111_1100_0000UL,
            0x3FE0_ECF5_6C00_0000UL,
            0x3FE0_C971_5000_0000UL,
            0x3FE0_A681_0A00_0000UL,
            0x3FE0_8421_0800_0000UL,
            0x3FE0_624D_D300_0000UL,
            0x3FE0_4104_1000_0000UL,
            0x3FE0_2040_8100_0000UL,
            0x3FE0_0000_0000_0000UL,
        ];

    // contract: exact CORE-MATH logarithm table `tl`; changing a bit changes log32 results.
    private static ReadOnlySpan<ulong> LogarithmTableBits =>
        [
            0xBD23_B408_15CD_0628UL,
            0x3F8F_C0A8_90FB_B514UL,
            0x3F9F_829B_1E78_0B98UL,
            0x3FA7_7458_F532_C948UL,
            0x3FAF_0A30_C211_4EF2UL,
            0x3FB3_41D7_93BB_C7F7UL,
            0x3FB6_F0D2_8D25_6172UL,
            0x3FBA_926D_3A6A_CB89UL,
            0x3FBE_2707_722A_E90CUL,
            0x3FC0_D77E_7A90_896CUL,
            0x3FC2_9552_F6FF_F036UL,
            0x3FC4_4D2B_6C5B_7831UL,
            0x3FC5_FF30_6EE7_8EE7UL,
            0x3FC7_AB89_0410_D41CUL,
            0x3FC9_525A_9E34_51C7UL,
            0x3FCA_F3C9_4ED0_BB06UL,
            0x3FCC_8FF7_C59A_9535UL,
            0x3FCE_2707_6D5A_EDF9UL,
            0x3FCF_B918_6B5E_393EUL,
            0x3FD0_A324_E38B_8E6DUL,
            0x3FD1_675C_ACAB_A398UL,
            0x3FD2_2941_FC0F_76EFUL,
            0x3FD2_E8E2_BC31_1ABAUL,
            0x3FD3_A64C_56B1_4373UL,
            0x3FD4_618B_C31C_5C4CUL,
            0x3FD5_1AAD_874D_F5B7UL,
            0x3FD5_D1BD_BEA8_0754UL,
            0x3FD6_86C8_1D33_1238UL,
            0x3FD7_39D7_F6DB_CD90UL,
            0x3FD7_EAF8_3C82_AD4DUL,
            0x3FD8_9A33_8581_3FE4UL,
            0x3FD9_4794_1AA9_1484UL,
            0x3FD9_F323_EDBF_95D5UL,
            0x3FDA_9CEC_9A42_05D3UL,
            0x3FDB_44F7_7C5C_8CECUL,
            0x3FDB_EB4D_9EA7_1905UL,
            0x3FDC_8FF7_C69A_97ABUL,
            0x3FDD_32FE_7F38_E95FUL,
            0x3FDD_D46A_0501_C22AUL,
            0x3FDE_7442_617E_8511UL,
            0x3FDF_128F_5EAF_0476UL,
            0x3FDF_AF58_8DD8_F0A8UL,
            0x3FE0_2552_A5ED_CFC4UL,
            0x3FE0_723E_5C64_DE05UL,
            0x3FE0_BE72_E385_2947UL,
            0x3FE1_09F3_9D55_4B5CUL,
            0x3FE1_54C3_D2C4_D4AEUL,
            0x3FE1_9EE6_B38B_C834UL,
            0x3FE1_E85F_5EF0_3F95UL,
            0x3FE2_3130_D7FA_BE07UL,
            0x3FE2_795E_1219_AFE0UL,
            0x3FE2_C0E9_EC9C_8D50UL,
            0x3FE3_07D7_337F_0F83UL,
            0x3FE3_4E28_9CB4_E098UL,
            0x3FE3_93E0_D42E_28DEUL,
            0x3FE3_D902_6AD5_55BFUL,
            0x3FE4_1D8F_E866_7173UL,
            0x3FE4_618B_C1EC_5D87UL,
            0x3FE4_A4F8_5D30_3D80UL,
            0x3FE4_E7D8_127F_5A75UL,
            0x3FE5_2A2D_26DB_C470UL,
            0x3FE5_6BF9_D597_F25EUL,
            0x3FE5_AD40_4CB5_9DF2UL,
            0x3FE5_EE02_A928_153AUL,
            0x3FE6_2E42_FEFA_38B4UL,
        ];

    // contract: exact CORE-MATH fast polynomial `b`; grouping remains source-identical.
    private static ReadOnlySpan<ulong> FastPolynomialBits =>
        [0x3FF0_0000_0063_42EAUL, 0xBFE0_001F_7FDC_3977UL, 0x3FD5_54A4_E5CA_E9CFUL];

    // contract: exact CORE-MATH refinement polynomial `c`; grouping remains source-identical.
    private static ReadOnlySpan<ulong> RefinementPolynomialBits =>
        [
            0xBFE0_0000_0000_0000UL,
            0x3FD5_5555_5555_71CAUL,
            0xBFD0_0000_0000_2D85UL,
            0x3FC9_9999_87D0_C963UL,
            0xBFC5_5555_4059_A8BBUL,
            0x3FC2_4AEB_CF71_A38FUL,
            0xBFC0_01C7_3915_D758UL,
        ];

    /// <summary>Returns log(value), correctly rounded to binary32 ties-to-even.</summary>
    /// <exception cref="RandomInputException">The value is not positive and finite.</exception>
    internal static float Log(float value)
    {
        uint valueBits = BitConverter.SingleToUInt32Bits(value);
        if (valueBits == 0U || (valueBits & 0x8000_0000U) != 0U || valueBits >= 0x7F80_0000U)
        {
            throw new RandomInputException(
                "The CORE-MATH binary32 logarithm requires a positive finite value.",
                nameof(value)
            );
        }

        uint normalizedBits = valueBits;
        if (normalizedBits < (1U << 23))
        {
            // derived: IEEE-754 binary32 subnormal normalization from CORE-MATH `logf.c`.
            int normalizationShift = BitOperations.LeadingZeroCount(normalizedBits) - 8;
            normalizedBits <<= normalizationShift;
            normalizedBits = unchecked(normalizedBits - (uint)(normalizationShift << 23));
        }

        if (normalizedBits == (127U << 23))
        {
            return 0.0F;
        }

        // derived: IEEE-754 binary32/binary64 field widths and CORE-MATH's 64-bin index law.
        uint mantissa = normalizedBits & ((1U << 23) - 1U);
        uint tableIndex = (mantissa + (1U << (23 - 7))) >> (23 - 6);
        int exponent = (unchecked((int)normalizedBits) >> 23) - 127;
        ulong reducedValueBits = ((ulong)mantissa | (1023UL << 23)) << (52 - 23);

        double reducedValue =
            (
                BitConverter.UInt64BitsToDouble(reducedValueBits)
                * BitConverter.UInt64BitsToDouble(ReciprocalTableBits[(int)tableIndex])
            ) - 1.0;
        double reducedValueSquared = reducedValue * reducedValue;

        double exponentAndTable =
            exponent * BitConverter.UInt64BitsToDouble(0x3FE6_2E42_FEFA_39EFUL)
            + BitConverter.UInt64BitsToDouble(LogarithmTableBits[(int)tableIndex]);
        double linearApproximation =
            exponentAndTable + reducedValue * BitConverter.UInt64BitsToDouble(FastPolynomialBits[0]);
        double quadraticApproximation =
            reducedValueSquared
            * (
                BitConverter.UInt64BitsToDouble(FastPolynomialBits[1])
                + reducedValue * BitConverter.UInt64BitsToDouble(FastPolynomialBits[2])
            );
        double approximation = linearApproximation + quadraticApproximation;
        float upperBound = (float)approximation;
        float lowerBound = (float)(approximation + BitConverter.UInt64BitsToDouble(0x3DEF_0600_0000_0000UL));

        if (upperBound != lowerBound)
        {
            upperBound = Refine(value, exponent, tableIndex, reducedValue, reducedValueSquared);
        }

        return upperBound;
    }

    private static float Refine(
        float value,
        int exponent,
        uint tableIndex,
        double reducedValue,
        double reducedValueSquared
    )
    {
        double firstPolynomialPair =
            BitConverter.UInt64BitsToDouble(RefinementPolynomialBits[0])
            + reducedValue * BitConverter.UInt64BitsToDouble(RefinementPolynomialBits[1]);
        double secondPolynomialPair =
            BitConverter.UInt64BitsToDouble(RefinementPolynomialBits[2])
            + reducedValue * BitConverter.UInt64BitsToDouble(RefinementPolynomialBits[3]);
        double finalPolynomialGroup =
            BitConverter.UInt64BitsToDouble(RefinementPolynomialBits[4])
            + reducedValue * BitConverter.UInt64BitsToDouble(RefinementPolynomialBits[5])
            + reducedValueSquared * BitConverter.UInt64BitsToDouble(RefinementPolynomialBits[6]);
        double nestedPolynomial = secondPolynomialPair + reducedValueSquared * finalPolynomialGroup;
        double polynomial = firstPolynomialPair + reducedValueSquared * nestedPolynomial;
        double refinement = reducedValueSquared * polynomial;

        float distanceFromOne = value - 1.0F;
        uint absoluteDistanceBits = BitConverter.SingleToUInt32Bits(distanceFromOne) & 0x7FFF_FFFFU;
        if (BitConverter.UInt32BitsToSingle(absoluteDistanceBits) < BitConverter.UInt32BitsToSingle(0x3A80_0000U))
        {
            return (float)(reducedValue + refinement);
        }

        refinement -= BitConverter.UInt64BitsToDouble(0x3CE0_CA86_C389_8D00UL) * exponent;
        refinement += reducedValue;
        refinement +=
            BitConverter.UInt64BitsToDouble(LogarithmTableBits[(int)tableIndex])
            - BitConverter.UInt64BitsToDouble(LogarithmTableBits[0]);
        double exponentContribution = exponent * BitConverter.UInt64BitsToDouble(0x3FE6_2E42_FEFA_3A00UL);
        double approximation = exponentContribution + refinement;
        float upperBound = (float)approximation;

        ulong approximationBits = BitConverter.DoubleToUInt64Bits(approximation);
        if ((approximationBits & ((1UL << 28) - 1UL)) == 0UL)
        {
            double residual = exponentContribution - approximation + refinement;
            approximation += residual * 64.0;
            upperBound = (float)approximation;
        }

        return upperBound;
    }
}
