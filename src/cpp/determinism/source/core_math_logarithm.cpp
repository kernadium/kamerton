#include "core_math_logarithm.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

/*
 * Correctly-rounded logarithm algorithm and tables:
 * Copyright (c) 2023-2026 Alexei Sibidanov and Paul Zimmermann.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#ifdef __clang__
// PRNG-001 normal conversion uses this correctly rounded logarithm, whose
// known-answer words stay exact, whatever the build's contraction mode.
#pragma clang fp contract(off)
#endif

namespace kamerton::determinism::detail {
namespace {

// Mechanical C++23 rendering of CORE-MATH logf.c at revision
// 269440ffe229e3f825cb029f1ba89c8cdd7244da. The retained upstream source is
// authenticated as SHA-256
// 92c878fb172d9125fb6a20e04fb2fa84f03bc4decb4f483d74bc6d13dae26067.
constexpr std::array<double, 65U> reciprocal_table{
    0x1p+0,
    0x1.f81f82p-1,
    0x1.f07c1fp-1,
    0x1.e9131acp-1,
    0x1.e1e1e1ep-1,
    0x1.dae6077p-1,
    0x1.d41d41dp-1,
    0x1.cd85689p-1,
    0x1.c71c71cp-1,
    0x1.c0e0704p-1,
    0x1.bacf915p-1,
    0x1.b4e81b5p-1,
    0x1.af286bdp-1,
    0x1.a98ef6p-1,
    0x1.a41a41ap-1,
    0x1.9ec8e95p-1,
    0x1.999999ap-1,
    0x1.948b0fdp-1,
    0x1.8f9c19p-1,
    0x1.8acb90fp-1,
    0x1.8618618p-1,
    0x1.8181818p-1,
    0x1.7d05f41p-1,
    0x1.78a4c81p-1,
    0x1.745d174p-1,
    0x1.702e05cp-1,
    0x1.6c16c17p-1,
    0x1.6816817p-1,
    0x1.642c859p-1,
    0x1.605816p-1,
    0x1.5c9882cp-1,
    0x1.58ed231p-1,
    0x1.5555555p-1,
    0x1.51d07ebp-1,
    0x1.4e5e0a7p-1,
    0x1.4afd6ap-1,
    0x1.47ae148p-1,
    0x1.446f865p-1,
    0x1.4141414p-1,
    0x1.3e22cbdp-1,
    0x1.3b13b14p-1,
    0x1.3813814p-1,
    0x1.3521cfbp-1,
    0x1.323e34ap-1,
    0x1.2f684bep-1,
    0x1.2c9fb4ep-1,
    0x1.29e412ap-1,
    // CORE-MATH reciprocal coefficient, not Euler's constant.
    // Owner: CPP shared.
    // NOLINTNEXTLINE(modernize-use-std-numbers)
    0x1.27350b9p-1,
    0x1.2492492p-1,
    0x1.21fb781p-1,
    0x1.1f7047ep-1,
    0x1.1cf06aep-1,
    0x1.1a7b961p-1,
    0x1.1811812p-1,
    0x1.15b1e5fp-1,
    0x1.135c811p-1,
    0x1.1111111p-1,
    0x1.0ecf56cp-1,
    0x1.0c9715p-1,
    0x1.0a6810ap-1,
    0x1.0842108p-1,
    0x1.0624dd3p-1,
    0x1.041041p-1,
    0x1.0204081p-1,
    0.5,
};

constexpr std::array<double, 65U> logarithm_table{
    -0x1.3b40815cd0628p-45,
    0x1.fc0a890fbb514p-7,
    0x1.f829b1e780b98p-6,
    0x1.77458f532c948p-5,
    0x1.f0a30c2114ef2p-5,
    0x1.341d793bbc7f7p-4,
    0x1.6f0d28d256172p-4,
    0x1.a926d3a6acb89p-4,
    0x1.e2707722ae90cp-4,
    0x1.0d77e7a90896cp-3,
    0x1.29552f6fff036p-3,
    0x1.44d2b6c5b7831p-3,
    0x1.5ff306ee78ee7p-3,
    0x1.7ab890410d41cp-3,
    0x1.9525a9e3451c7p-3,
    0x1.af3c94ed0bb06p-3,
    0x1.c8ff7c59a9535p-3,
    0x1.e27076d5aedf9p-3,
    0x1.fb9186b5e393ep-3,
    0x1.0a324e38b8e6dp-2,
    0x1.1675cacaba398p-2,
    0x1.22941fc0f76efp-2,
    0x1.2e8e2bc311abap-2,
    0x1.3a64c56b14373p-2,
    // CORE-MATH table coefficient, not inverse pi; preserve exact bits.
    // Owner: CPP shared.
    // NOLINTNEXTLINE(modernize-use-std-numbers)
    0x1.4618bc31c5c4cp-2,
    0x1.51aad874df5b7p-2,
    0x1.5d1bdbea80754p-2,
    0x1.686c81d331238p-2,
    0x1.739d7f6dbcd9p-2,
    0x1.7eaf83c82ad4dp-2,
    0x1.89a3385813fe4p-2,
    0x1.947941aa91484p-2,
    0x1.9f323edbf95d5p-2,
    0x1.a9cec9a4205d3p-2,
    0x1.b44f77c5c8cecp-2,
    0x1.beb4d9ea71905p-2,
    0x1.c8ff7c69a97abp-2,
    0x1.d32fe7f38e95fp-2,
    0x1.dd46a0501c22ap-2,
    0x1.e7442617e8511p-2,
    0x1.f128f5eaf0476p-2,
    0x1.faf588dd8f0a8p-2,
    0x1.02552a5edcfc4p-1,
    0x1.0723e5c64de05p-1,
    0x1.0be72e3852947p-1,
    0x1.109f39d554b5cp-1,
    0x1.154c3d2c4d4aep-1,
    0x1.19ee6b38bc834p-1,
    0x1.1e85f5ef03f95p-1,
    0x1.23130d7fabe07p-1,
    // CORE-MATH table coefficient, not inverse sqrt(3); preserve exact bits.
    // Owner: CPP shared.
    // NOLINTNEXTLINE(modernize-use-std-numbers)
    0x1.2795e1219afep-1,
    0x1.2c0e9ec9c8d5p-1,
    0x1.307d7337f0f83p-1,
    0x1.34e289cb4e098p-1,
    0x1.393e0d42e28dep-1,
    0x1.3d9026ad555bfp-1,
    0x1.41d8fe8667173p-1,
    0x1.4618bc1ec5d87p-1,
    0x1.4a4f85d303d8p-1,
    0x1.4e7d8127f5a75p-1,
    0x1.52a2d26dbc47p-1,
    0x1.56bf9d597f25ep-1,
    0x1.5ad404cb59df2p-1,
    0x1.5ee02a928153ap-1,
    // CORE-MATH table correction differs from ln(2); preserve exact bits.
    // Owner: CPP shared.
    // NOLINTNEXTLINE(modernize-use-std-numbers)
    0x1.62e42fefa38b4p-1,
};

constexpr std::array<double, 3U> fast_polynomial{
    0x1.00000006342eap+0,
    -0x1.0001f7fdc3977p-1,
    0x1.554a4e5cae9cfp-2,
};

constexpr std::array<double, 7U> refinement_polynomial{
    -0x1p-1,
    0x1.55555555571cap-2,
    -0x1.0000000002d85p-2,
    0x1.9999987d0c963p-3,
    -0x1.555554059a8bbp-3,
    0x1.24aebcf71a38fp-3,
    -0x1.001c73915d758p-3,
};

} // namespace

float core_math_logarithm(float value) {
  std::uint32_t value_bits = std::bit_cast<std::uint32_t>(value);
  if (value_bits < (1U << 23U)) {
    const unsigned int shift =
        static_cast<unsigned int>(std::countl_zero(value_bits)) - 8U;
    value_bits <<= shift;
    value_bits -= shift << 23U;
  }
  if (value_bits == (127U << 23U)) {
    return 0.0F;
  }

  const std::uint32_t mantissa = value_bits & ((1U << 23U) - 1U);
  const std::size_t table_index =
      static_cast<std::size_t>((mantissa + (1U << (23U - 7U))) >> (23U - 6U));
  const std::int32_t exponent =
      // Arithmetic signed shift recovers the negative subnormal exponent.
      // Owner: CPP shared.
      // NOLINTNEXTLINE(bugprone-signed-bitwise)
      (static_cast<std::int32_t>(value_bits) >> 23U) - 127;
  const std::uint64_t reduced_bits =
      (static_cast<std::uint64_t>(mantissa) | (1023ULL << 23U)) << (52U - 23U);
  const double reduced =
      (std::bit_cast<double>(reduced_bits) * reciprocal_table[table_index]) -
      1.0;
  const double reduced_squared = reduced * reduced;
  double approximation =
      // Exact CORE-MATH fast-path coefficient; preserve the retained spelling.
      // Owner: CPP shared.
      // NOLINTNEXTLINE(modernize-use-std-numbers)
      (((static_cast<double>(exponent) * 0x1.62e42fefa39efp-1) +
        logarithm_table[table_index]) +
       (reduced * fast_polynomial[0])) +
      (reduced_squared * (fast_polynomial[1] + (reduced * fast_polynomial[2])));
  float upper = static_cast<float>(approximation);
  const float lower = static_cast<float>(approximation + 0x1.f06p-33);
  if (upper == lower) {
    return upper;
  }

  double refinement =
      reduced_squared *
      ((refinement_polynomial[0] + (reduced * refinement_polynomial[1])) +
       (reduced_squared *
        ((refinement_polynomial[2] + (reduced * refinement_polynomial[3])) +
         (reduced_squared *
          (refinement_polynomial[4] + (reduced * refinement_polynomial[5]) +
           (reduced_squared * refinement_polynomial[6]))))));
  if (std::fabs(value - 1.0F) < 0x1p-10F) {
    return static_cast<float>(reduced + refinement);
  }
  refinement -= 0x1.0ca86c3898dp-49 * static_cast<double>(exponent);
  refinement += reduced;
  refinement += logarithm_table[table_index] - logarithm_table[0];
  const double exponent_term =
      // CORE-MATH refinement coefficient differs from ln(2); preserve exact
      // bits. Owner: CPP shared.
      // NOLINTNEXTLINE(modernize-use-std-numbers)
      static_cast<double>(exponent) * 0x1.62e42fefa3ap-1;
  approximation = exponent_term + refinement;
  upper = static_cast<float>(approximation);
  const std::uint64_t approximation_bits =
      std::bit_cast<std::uint64_t>(approximation);
  if ((approximation_bits & ((1ULL << 28U) - 1ULL)) == 0U) {
    const double residual = (exponent_term - approximation) + refinement;
    approximation += residual * 64.0;
    upper = static_cast<float>(approximation);
  }
  return upper;
}

} // namespace kamerton::determinism::detail
