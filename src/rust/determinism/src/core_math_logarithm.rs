//! Mechanical Rust port of the frozen CORE-MATH binary32 `logf.c` implementation.

use super::RandomInputError;

pub(super) const UPSTREAM_REVISION: &str = "269440ffe229e3f825cb029f1ba89c8cdd7244da";
pub(super) const UPSTREAM_SOURCE_SHA256: &str =
    "92c878fb172d9125fb6a20e04fb2fa84f03bc4decb4f483d74bc6d13dae26067";
pub(super) const PORT_REVISION: &str = "rust_core_math_logf_port_v1";

const RECIPROCAL_TABLE_BITS: [u64; 65] = [
    0x3FF0_0000_0000_0000,
    0x3FEF_81F8_2000_0000,
    0x3FEF_07C1_F000_0000,
    0x3FEE_9131_AC00_0000,
    0x3FEE_1E1E_1E00_0000,
    0x3FED_AE60_7700_0000,
    0x3FED_41D4_1D00_0000,
    0x3FEC_D856_8900_0000,
    0x3FEC_71C7_1C00_0000,
    0x3FEC_0E07_0400_0000,
    0x3FEB_ACF9_1500_0000,
    0x3FEB_4E81_B500_0000,
    0x3FEA_F286_BD00_0000,
    0x3FEA_98EF_6000_0000,
    0x3FEA_41A4_1A00_0000,
    0x3FE9_EC8E_9500_0000,
    0x3FE9_9999_9A00_0000,
    0x3FE9_48B0_FD00_0000,
    0x3FE8_F9C1_9000_0000,
    0x3FE8_ACB9_0F00_0000,
    0x3FE8_6186_1800_0000,
    0x3FE8_1818_1800_0000,
    0x3FE7_D05F_4100_0000,
    0x3FE7_8A4C_8100_0000,
    0x3FE7_45D1_7400_0000,
    0x3FE7_02E0_5C00_0000,
    0x3FE6_C16C_1700_0000,
    0x3FE6_8168_1700_0000,
    0x3FE6_42C8_5900_0000,
    0x3FE6_0581_6000_0000,
    0x3FE5_C988_2C00_0000,
    0x3FE5_8ED2_3100_0000,
    0x3FE5_5555_5500_0000,
    0x3FE5_1D07_EB00_0000,
    0x3FE4_E5E0_A700_0000,
    0x3FE4_AFD6_A000_0000,
    0x3FE4_7AE1_4800_0000,
    0x3FE4_46F8_6500_0000,
    0x3FE4_1414_1400_0000,
    0x3FE3_E22C_BD00_0000,
    0x3FE3_B13B_1400_0000,
    0x3FE3_8138_1400_0000,
    0x3FE3_521C_FB00_0000,
    0x3FE3_23E3_4A00_0000,
    0x3FE2_F684_BE00_0000,
    0x3FE2_C9FB_4E00_0000,
    0x3FE2_9E41_2A00_0000,
    0x3FE2_7350_B900_0000,
    0x3FE2_4924_9200_0000,
    0x3FE2_1FB7_8100_0000,
    0x3FE1_F704_7E00_0000,
    0x3FE1_CF06_AE00_0000,
    0x3FE1_A7B9_6100_0000,
    0x3FE1_8118_1200_0000,
    0x3FE1_5B1E_5F00_0000,
    0x3FE1_35C8_1100_0000,
    0x3FE1_1111_1100_0000,
    0x3FE0_ECF5_6C00_0000,
    0x3FE0_C971_5000_0000,
    0x3FE0_A681_0A00_0000,
    0x3FE0_8421_0800_0000,
    0x3FE0_624D_D300_0000,
    0x3FE0_4104_1000_0000,
    0x3FE0_2040_8100_0000,
    0x3FE0_0000_0000_0000,
];

const LOGARITHM_TABLE_BITS: [u64; 65] = [
    0xBD23_B408_15CD_0628,
    0x3F8F_C0A8_90FB_B514,
    0x3F9F_829B_1E78_0B98,
    0x3FA7_7458_F532_C948,
    0x3FAF_0A30_C211_4EF2,
    0x3FB3_41D7_93BB_C7F7,
    0x3FB6_F0D2_8D25_6172,
    0x3FBA_926D_3A6A_CB89,
    0x3FBE_2707_722A_E90C,
    0x3FC0_D77E_7A90_896C,
    0x3FC2_9552_F6FF_F036,
    0x3FC4_4D2B_6C5B_7831,
    0x3FC5_FF30_6EE7_8EE7,
    0x3FC7_AB89_0410_D41C,
    0x3FC9_525A_9E34_51C7,
    0x3FCA_F3C9_4ED0_BB06,
    0x3FCC_8FF7_C59A_9535,
    0x3FCE_2707_6D5A_EDF9,
    0x3FCF_B918_6B5E_393E,
    0x3FD0_A324_E38B_8E6D,
    0x3FD1_675C_ACAB_A398,
    0x3FD2_2941_FC0F_76EF,
    0x3FD2_E8E2_BC31_1ABA,
    0x3FD3_A64C_56B1_4373,
    0x3FD4_618B_C31C_5C4C,
    0x3FD5_1AAD_874D_F5B7,
    0x3FD5_D1BD_BEA8_0754,
    0x3FD6_86C8_1D33_1238,
    0x3FD7_39D7_F6DB_CD90,
    0x3FD7_EAF8_3C82_AD4D,
    0x3FD8_9A33_8581_3FE4,
    0x3FD9_4794_1AA9_1484,
    0x3FD9_F323_EDBF_95D5,
    0x3FDA_9CEC_9A42_05D3,
    0x3FDB_44F7_7C5C_8CEC,
    0x3FDB_EB4D_9EA7_1905,
    0x3FDC_8FF7_C69A_97AB,
    0x3FDD_32FE_7F38_E95F,
    0x3FDD_D46A_0501_C22A,
    0x3FDE_7442_617E_8511,
    0x3FDF_128F_5EAF_0476,
    0x3FDF_AF58_8DD8_F0A8,
    0x3FE0_2552_A5ED_CFC4,
    0x3FE0_723E_5C64_DE05,
    0x3FE0_BE72_E385_2947,
    0x3FE1_09F3_9D55_4B5C,
    0x3FE1_54C3_D2C4_D4AE,
    0x3FE1_9EE6_B38B_C834,
    0x3FE1_E85F_5EF0_3F95,
    0x3FE2_3130_D7FA_BE07,
    0x3FE2_795E_1219_AFE0,
    0x3FE2_C0E9_EC9C_8D50,
    0x3FE3_07D7_337F_0F83,
    0x3FE3_4E28_9CB4_E098,
    0x3FE3_93E0_D42E_28DE,
    0x3FE3_D902_6AD5_55BF,
    0x3FE4_1D8F_E866_7173,
    0x3FE4_618B_C1EC_5D87,
    0x3FE4_A4F8_5D30_3D80,
    0x3FE4_E7D8_127F_5A75,
    0x3FE5_2A2D_26DB_C470,
    0x3FE5_6BF9_D597_F25E,
    0x3FE5_AD40_4CB5_9DF2,
    0x3FE5_EE02_A928_153A,
    0x3FE6_2E42_FEFA_38B4,
];

const FAST_POLYNOMIAL_BITS: [u64; 3] = [
    0x3FF0_0000_0063_42EA,
    0xBFE0_001F_7FDC_3977,
    0x3FD5_54A4_E5CA_E9CF,
];

const REFINEMENT_POLYNOMIAL_BITS: [u64; 7] = [
    0xBFE0_0000_0000_0000,
    0x3FD5_5555_5555_71CA,
    0xBFD0_0000_0000_2D85,
    0x3FC9_9999_87D0_C963,
    0xBFC5_5555_4059_A8BB,
    0x3FC2_4AEB_CF71_A38F,
    0xBFC0_01C7_3915_D758,
];

pub(super) fn logarithm(value: f32) -> Result<f32, RandomInputError> {
    let value_bits = value.to_bits();
    if value_bits == 0 || value_bits & 0x8000_0000 != 0 || value_bits >= 0x7F80_0000 {
        return Err(RandomInputError::StrictNormalMathInputInvalid);
    }
    let normalized_bits = normalize(value_bits);
    if normalized_bits == 127 << 23 {
        return Ok(0.0);
    }
    Ok(approximate(value, normalized_bits))
}

fn normalize(value_bits: u32) -> u32 {
    if value_bits >= 1 << 23 {
        return value_bits;
    }
    let shift = value_bits.leading_zeros() - 8;
    (value_bits << shift).wrapping_sub(shift << 23)
}

fn approximate(value: f32, normalized_bits: u32) -> f32 {
    let mantissa = normalized_bits & ((1 << 23) - 1);
    let table_index = ((mantissa + (1 << 16)) >> 17) as usize;
    let exponent = ((normalized_bits as i32) >> 23) - 127;
    let reduced_bits = (u64::from(mantissa) | (1023_u64 << 23)) << 29;
    let reduced =
        f64::from_bits(reduced_bits) * f64::from_bits(RECIPROCAL_TABLE_BITS[table_index]) - 1.0;
    let reduced_squared = reduced * reduced;

    let exponent_and_table = f64::from(exponent) * f64::from_bits(0x3FE6_2E42_FEFA_39EF)
        + f64::from_bits(LOGARITHM_TABLE_BITS[table_index]);
    let linear = exponent_and_table + reduced * f64::from_bits(FAST_POLYNOMIAL_BITS[0]);
    let quadratic = reduced_squared
        * (f64::from_bits(FAST_POLYNOMIAL_BITS[1])
            + reduced * f64::from_bits(FAST_POLYNOMIAL_BITS[2]));
    let approximation = linear + quadratic;
    let upper = approximation as f32;
    let lower = (approximation + f64::from_bits(0x3DEF_0600_0000_0000)) as f32;
    if upper == lower {
        upper
    } else {
        refine(value, exponent, table_index, reduced, reduced_squared)
    }
}

fn refine(
    value: f32,
    exponent: i32,
    table_index: usize,
    reduced: f64,
    reduced_squared: f64,
) -> f32 {
    let first_pair = f64::from_bits(REFINEMENT_POLYNOMIAL_BITS[0])
        + reduced * f64::from_bits(REFINEMENT_POLYNOMIAL_BITS[1]);
    let second_pair = f64::from_bits(REFINEMENT_POLYNOMIAL_BITS[2])
        + reduced * f64::from_bits(REFINEMENT_POLYNOMIAL_BITS[3]);
    let final_group = f64::from_bits(REFINEMENT_POLYNOMIAL_BITS[4])
        + reduced * f64::from_bits(REFINEMENT_POLYNOMIAL_BITS[5])
        + reduced_squared * f64::from_bits(REFINEMENT_POLYNOMIAL_BITS[6]);
    let nested = second_pair + reduced_squared * final_group;
    let polynomial = first_pair + reduced_squared * nested;
    let mut refinement = reduced_squared * polynomial;

    let distance_bits = (value - 1.0).to_bits() & 0x7FFF_FFFF;
    if f32::from_bits(distance_bits) < f32::from_bits(0x3A80_0000) {
        return (reduced + refinement) as f32;
    }
    refinement -= f64::from_bits(0x3CE0_CA86_C389_8D00) * f64::from(exponent);
    refinement += reduced;
    refinement +=
        f64::from_bits(LOGARITHM_TABLE_BITS[table_index]) - f64::from_bits(LOGARITHM_TABLE_BITS[0]);
    finish_refinement(exponent, refinement)
}

fn finish_refinement(exponent: i32, refinement: f64) -> f32 {
    let exponent_contribution = f64::from(exponent) * f64::from_bits(0x3FE6_2E42_FEFA_3A00);
    let mut approximation = exponent_contribution + refinement;
    let mut upper = approximation as f32;
    if approximation.to_bits() & ((1_u64 << 28) - 1) == 0 {
        let residual = exponent_contribution - approximation + refinement;
        approximation += residual * 64.0;
        upper = approximation as f32;
    }
    upper
}

#[cfg(test)]
mod when_core_math_logarithm_is_evaluated {
    use rstest::rstest;

    use super::logarithm;
    use crate::RandomInputError;

    #[rstest]
    #[case::minimum_subnormal(0x0000_0001, 0xC2CE_8ED0)]
    #[case::maximum_subnormal(0x007F_FFFF, 0xC2AE_AC50)]
    #[case::minimum_normal(0x0080_0000, 0xC2AE_AC50)]
    #[case::next_normal(0x0080_0001, 0xC2AE_AC50)]
    #[case::one_half(0x3F00_0000, 0xBF31_7218)]
    #[case::sqrt_one_half(0x3F35_04F3, 0xBEB1_7219)]
    #[case::below_one(0x3F7F_FFFF, 0xB380_0000)]
    #[case::one(0x3F80_0000, 0x0000_0000)]
    #[case::above_one(0x3F80_0001, 0x33FF_FFFF)]
    #[case::two(0x4000_0000, 0x3F31_7218)]
    #[case::ten_plus(0x4120_0001, 0x4013_5D8E)]
    #[case::maximum_finite(0x7F7F_FFFF, 0x42B1_7218)]
    fn should_match_frozen_bits_when_positive_finite_input_is_evaluated(
        #[case] input_bits: u32,
        #[case] expected_bits: u32,
    ) {
        // Given: one retained CORE-MATH input and correctly rounded result.

        // When: the mechanical port evaluates its admitted domain.
        let observed = logarithm(f32::from_bits(input_bits));

        // Then: the exact binary32 result is retained.
        assert_eq!(observed.map(f32::to_bits), Ok(expected_bits));
    }

    #[rstest]
    #[case::positive_zero(0x0000_0000)]
    #[case::negative_zero(0x8000_0000)]
    #[case::negative_one(0xBF80_0000)]
    #[case::positive_infinity(0x7F80_0000)]
    #[case::nan(0x7FC0_0001)]
    fn should_refuse_when_input_is_not_positive_and_finite(#[case] input_bits: u32) {
        // Given: a value outside the CORE-MATH port's admitted domain.

        // When: logarithm evaluation validates it.
        let observed = logarithm(f32::from_bits(input_bits));

        // Then: the typed strict-math refusal is returned.
        assert_eq!(
            observed,
            Err(RandomInputError::StrictNormalMathInputInvalid)
        );
    }
}
