#include "doctest/doctest.h"

// Exact KATs of the cpp_hip optimizer device program through the typed port.
// Every expected word below is derived from exact rational binary32 arithmetic
// and binary64 quantization following OPT-AGE-001, OPT-STATE-001, and
// NUMERICS-001 (or by hand where a comment shows the dyadic derivation).

#include "../../optimizer/optimizer_state_test_support.hpp"
#include "hip_optimizer_program_test_support.hpp"
#include "kamerton/cryptography/sha256.hpp"

using namespace kamerton::hip::backend::optimizer_program_test_support;
using namespace kamerton::hip::backend::optimizer_test_support;
using kamerton::hip::optimizer::optimizer_state_test_support::word_digest;

namespace {

TEST_CASE("Should advance only active cohort products when a freeze mask "
          "selects cohorts") {
  // Given: dyadic products at ages 0, 1, 3 and 0 with cohort 1 frozen.
  const std::array<float, 4U> first{1.0F, 0.5F, 0.125F, 1.0F};
  const std::array<float, 4U> second{1.0F, 0.75F, 0.421875F, 1.0F};
  const std::array<std::uint8_t, 4U> frozen{0U, 1U, 0U, 0U};
  // When: one apply advances every active cohort once.
  const auto next =
      advance(upload(first), upload(second), upload(frozen), 0.5F, 0.75F);
  // Then: derived (OPT-AGE-001 product_update): active products multiply by
  // 0.5 and 0.75 exactly; the frozen cohort keeps 0.5 and 0.75.
  constexpr std::array<std::uint32_t, 4U> expected_first{
      0x3f00'0000U, 0x3f00'0000U, 0x3d80'0000U, 0x3f00'0000U};
  constexpr std::array<std::uint32_t, 4U> expected_second{
      0x3f40'0000U, 0x3f40'0000U, 0x3ea2'0000U, 0x3f40'0000U};
  require_words(download<float>(next.first), expected_first, "first product");
  require_words(download<float>(next.second), expected_second,
                "second product");
}

TEST_CASE("Should reproduce sequential binary32 products when a cohort ages "
          "ten thousand times") {
  // Given: fresh products for an active and a frozen cohort; beta_one 0.9 and
  // beta_two 0.999 as materialized binary32 configuration values.
  const std::array<float, 2U> fresh{1.0F, 1.0F};
  const std::array<std::uint8_t, 2U> frozen{0U, 1U};
  const auto mask = upload(frozen);
  ProductOutcome products{.first = upload(fresh), .second = upload(fresh)};
  struct Checkpoint final {
    std::uint32_t age;
    std::uint32_t first;
    std::uint32_t second;
  };
  // Derived by sequential R32 products without pow (optimizer_reference.py);
  // beta_one first reaches its subnormal fixed point 0x00000004 at age 964.
  constexpr std::array checkpoints{
      Checkpoint{.age = 1U, .first = 0x3f66'6666U, .second = 0x3f7f'be77U},
      Checkpoint{.age = 10U, .first = 0x3eb2'85f8U, .second = 0x3f7d'7397U},
      Checkpoint{.age = 100U, .first = 0x37de'd005U, .second = 0x3f67'a088U},
      Checkpoint{.age = 1000U, .first = 0x0000'0004U, .second = 0x3ebc'4335U},
      Checkpoint{.age = 10000U, .first = 0x0000'0004U, .second = 0x383d'7ed2U}};
  std::size_t next_checkpoint = 0U;
  // When: each apply consumes the previous apply's fresh product views.
  for (std::uint32_t age = 1U; age <= 10000U; ++age) {
    products = advance(products.first, products.second, mask, 0.9F, 0.999F);
    if (age != checkpoints.at(next_checkpoint).age) {
      continue;
    }
    // Then: the active cohort equals the sequential words; the frozen cohort
    // keeps exact one.
    CAPTURE(age);
    const auto &checkpoint = checkpoints.at(next_checkpoint);
    const std::array<std::uint32_t, 2U> expected_first{checkpoint.first,
                                                       0x3f80'0000U};
    const std::array<std::uint32_t, 2U> expected_second{checkpoint.second,
                                                        0x3f80'0000U};
    require_words(download<float>(products.first), expected_first, "first");
    require_words(download<float>(products.second), expected_second, "second");
    ++next_checkpoint;
  }
  CHECK(next_checkpoint == checkpoints.size());
}

TEST_CASE("Should apply the reference association when binary32 moments "
          "update") {
  // Given: learning_rate 0.5, betas 0.5 and 0.75, epsilon 1, weight_decay 0.5;
  // advanced products 0.5 and 0.75 for cohorts 0..2 and a frozen cohort 3.
  // Element 0 (w=2, g=1): m=0.5, v=0.25, corrected 1 and 1, direction 1/2,
  // w'=2*0.75-0.25=1.25 (bias: 1.75). Element 1 (g=0) still decays: 1.5.
  // Element 2 (w=-4, g=-2) divides by 3 and rounds (reference words).
  const std::array<float, 4U> parameter{2.0F, 2.0F, -4.0F, 7.0F};
  const std::array<float, 4U> gradient{1.0F, 0.0F, -2.0F, 3.0F};
  const std::array<float, 4U> first{0.0F, 0.0F, 0.0F, 0.25F};
  const std::array<float, 4U> second{0.0F, 0.0F, 0.0F, 0.5F};
  const std::array<float, 4U> next_first{0.5F, 0.5F, 0.5F, 1.0F};
  const std::array<float, 4U> next_second{0.75F, 0.75F, 0.75F, 1.0F};
  const std::array<std::uint8_t, 4U> frozen{0U, 0U, 0U, 1U};
  constexpr std::array rows{
      Binary32Row{.case_id = "decayed_matrix",
                  .decays = true,
                  .parameter = {0x3fa0'0000U, 0x3fc0'0000U, 0xc02a'aaabU,
                                0x40e0'0000U}},
      Binary32Row{.case_id = "undecayed_bias",
                  .decays = false,
                  .parameter = {0x3fe0'0000U, 0x4000'0000U, 0xc06a'aaabU,
                                0x40e0'0000U}}};
  constexpr std::array<std::uint32_t, 4U> expected_first{
      0x3f00'0000U, 0U, 0xbf80'0000U, 0x3e80'0000U};
  constexpr std::array<std::uint32_t, 4U> expected_second{
      0x3e80'0000U, 0U, 0x3f80'0000U, 0x3f00'0000U};
  for (const auto &row : rows) {
    CAPTURE(row.case_id);
    // When: one program updates every element of its cohort.
    // Then: every word equals the reference; the frozen element is unchanged.
    require_binary32_moment_update(
        parameter, gradient, first, second, next_first, next_second, frozen,
        {.learning_rate = 0.5F,
         .beta_one = 0.5F,
         .beta_two = 0.75F,
         .optimizer_epsilon = 1.0F,
         .weight_decay = 0.5F,
         .decays = row.decays,
         .cohort_layout = {.base = 0U,
                           .divisor = 1U,
                           .kind = port::CohortIndexKind::flat}},
        row.parameter, expected_first, expected_second);
  }
}

TEST_CASE("Should round every primitive like the reference when realistic "
          "binary32 values update") {
  // Given: the ordinary configuration (learning_rate 0.01, betas 0.9/0.999,
  // epsilon 1e-8, weight_decay 0.1) and products advanced to age 3; every
  // literal rounds to the same binary32 word directly or through binary64.
  const std::array<float, 6U> parameter{0.3141592F, -1.2345678F, 0.0078125F,
                                        -3.5e-3F,   12.75F,      -0.333333F};
  const std::array<float, 6U> gradient{0.0271828F, -0.5F,  1.0e-6F,
                                       -7.25F,     0.125F, 3.0e-3F};
  const std::array<float, 6U> first{0.01F, -0.02F,  0.0F,
                                    -0.5F, 0.0625F, 1.5e-3F};
  const std::array<float, 6U> second{1.0e-4F, 4.0e-4F, 0.0F,
                                     0.25F,   3.0e-3F, 2.0e-6F};
  const std::array<float, 1U> next_first{std::bit_cast<float>(0x3f3a'9fbdU)};
  const std::array<float, 1U> next_second{std::bit_cast<float>(0x3f7f'3b98U)};
  const std::array<std::uint8_t, 1U> frozen{0U};
  // When: one row-addressed cohort owns all six elements.
  // Then: correctly rounded division and square root reproduce every word.
  constexpr std::array<std::uint32_t, 6U> expected_parameter{
      0x3e9f'7b04U, 0xbf9d'2d42U, 0x3ac7'ecacU,
      0x3a57'1488U, 0x414b'c16aU, 0xbeab'b350U};
  constexpr std::array<std::uint32_t, 6U> expected_first{
      0x3c3f'fe08U, 0xbd8b'4397U, 0x33d6'bf98U,
      0xbf96'6668U, 0x3d8c'cccdU, 0x3ad8'44d0U};
  constexpr std::array<std::uint32_t, 6U> expected_second{
      0x38d3'0e18U, 0x3a2a'49b4U, 0x2690'1d03U,
      0x3e9a'c89eU, 0x3b45'6f75U, 0x3606'afffU};
  require_binary32_moment_update(
      parameter, gradient, first, second, next_first, next_second, frozen,
      {.learning_rate = 0.01F,
       .beta_one = 0.9F,
       .beta_two = 0.999F,
       .optimizer_epsilon = 1.0e-8F,
       .weight_decay = 0.1F,
       .decays = true,
       .cohort_layout = {.base = 0U,
                         .divisor = 6U,
                         .kind = port::CohortIndexKind::row}},
      expected_parameter, expected_first, expected_second);
}

TEST_CASE("Should encode scale-one codes when hybrid moments reach the "
          "codebook endpoints") {
  // Given: the OPT-STATE-001 known_codes_at_scale_one signed values as g.
  auto hybrid = codec_case({-1.0F, -0.5F, -0.1F, -0.01F, -0.0001F, -0.0F, 0.0F,
                            0.0001F, 0.01F, 0.1F, 0.5F, 1.0F});
  // When: the block encodes its new logical moments.
  const auto outcome = run_hybrid(hybrid);
  // Then: first codes are the decision's literal codes; the rest are the
  // reference words.
  constexpr std::array<std::uint8_t, 12U> first_codes{
      0U, 35U, 64U, 96U, 120U, 127U, 127U, 134U, 158U, 190U, 219U, 255U};
  constexpr std::array<std::uint8_t, 12U> second_codes{
      255U, 148U, 62U, 14U, 0U, 0U, 0U, 0U, 14U, 62U, 148U, 255U};
  constexpr std::array<std::uint32_t, 12U> parameter{
      0x3fa0'0000U, 0x3f95'5555U, 0x3f85'd174U, 0x3f80'a238U,
      0x3f80'01a3U, 0x3f80'0000U, 0x3f80'0000U, 0x3f7f'fcb9U,
      0x3f7e'bb90U, 0x3f74'5d17U, 0x3f55'5555U, 0x3f40'0000U};
  constexpr std::array<std::uint32_t, 1U> unit_scale{0x3f80'0000U};
  require_codes(outcome.first_code, first_codes, "first_moment code");
  require_codes(outcome.second_code, second_codes, "second_moment code");
  require_words(outcome.parameter, parameter, "parameter");
  require_words(outcome.first_scale, unit_scale, "first_moment scale");
  require_words(outcome.second_scale, unit_scale, "second_moment scale");
}

TEST_CASE("Should keep the lower code when a normalized moment ties between "
          "two codebook entries") {
  // Given: exact binary64 midpoints. Signed: g = 0x3f059999 lies midway
  // between codes 220 and 221 (q8 midpoint KAT). Unsigned: R32(g*g) for
  // g = 0x3aec4b1c is 0x365a1a92, midway between codes 3 and 4 (reference
  // search); the second element 1.0 fixes both block scales at one.
  constexpr std::array rows{TieRow{.case_id = "signed_first_moment",
                                   .gradient = 0x3f05'9999U,
                                   .first_code = {220U, 255U},
                                   .second_code = {151U, 255U},
                                   .parameter = 0x3f54'1b56U},
                            TieRow{.case_id = "unsigned_second_moment",
                                   .gradient = 0x3aec'4b1cU,
                                   .first_code = {144U, 255U},
                                   .second_code = {3U, 255U},
                                   .parameter = 0x3f7f'c508U}};
  for (const auto &row : rows) {
    CAPTURE(row.case_id);
    // When: the tied quotients are encoded.
    const auto outcome =
        run_hybrid(codec_case({std::bit_cast<float>(row.gradient), 1.0F}));
    // Then: the lower code wins the exact tie.
    require_codes(outcome.first_code, row.first_code, "first_moment code");
    require_codes(outcome.second_code, row.second_code, "second_moment code");
    const std::array<std::uint32_t, 2U> parameter{row.parameter, 0x3f40'0000U};
    require_words(outcome.parameter, parameter, "parameter");
  }
}

TEST_CASE("Should keep subnormal and negative-absmax producer scales when "
          "hybrid blocks encode") {
  // Given: the q8 producer rows, one per 256-element block, rest zero.
  std::vector<float> gradient(768U, 0.0F);
  const std::array<std::uint32_t, 9U> planted{
      1U,    0x8000'0001U, 0x006c'e3eeU, 9U,          0x8000'0009U,
      0x4fU, 0xbf80'0000U, 0U,           0x8000'0000U};
  const std::array<std::size_t, 9U> at{0U,   1U,   2U,   256U, 257U,
                                       258U, 512U, 513U, 514U};
  for (std::size_t index = 0U; index < planted.size(); ++index) {
    gradient[at[index]] = std::bit_cast<float>(planted[index]);
  }
  // When: every block encodes its own absmax.
  const auto outcome = run_hybrid(codec_case(std::move(gradient)));
  // Then: producer scales survive exactly (subnormal squares vanish).
  const std::array<std::size_t, 12U> shown{0U,   1U,   2U,   3U,   256U, 257U,
                                           258U, 259U, 512U, 513U, 514U, 515U};
  constexpr std::array<std::uint8_t, 12U> first_codes{
      127U, 127U, 255U, 127U, 191U, 63U, 255U, 127U, 0U, 127U, 127U, 127U};
  constexpr std::array<std::uint8_t, 12U> second_codes{
      0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 255U, 0U, 0U, 0U};
  constexpr std::array<std::uint32_t, 3U> first_scale{0x006c'e3eeU, 0x4fU,
                                                      0x3f80'0000U};
  constexpr std::array<std::uint32_t, 3U> second_scale{0U, 0U, 0x3f80'0000U};
  require_codes(pick<std::uint8_t>(outcome.first_code, shown), first_codes,
                "first_moment code");
  require_codes(pick<std::uint8_t>(outcome.second_code, shown), second_codes,
                "second_moment code");
  require_words(outcome.first_scale, first_scale, "first_moment scale");
  require_words(outcome.second_scale, second_scale, "second_moment scale");
  CHECK(std::bit_cast<std::uint32_t>(outcome.parameter[512U]) == 0x3fa0'0000U);
}

TEST_CASE("Should scale each q8 block by its own elements when extremes sit at "
          "block boundaries") {
  // Given: 513 elements (blocks of 256, 256 and 1) whose extremes are the
  // last element of block 0 (0.5), the first and last of block 1 (2 and
  // -0.25) and the single final element (4).
  std::vector<float> gradient(513U, 0.0F);
  gradient[255U] = 0.5F;
  gradient[256U] = 2.0F;
  gradient[511U] = -0.25F;
  gradient[512U] = 4.0F;
  // When: the partial final block and both full blocks encode.
  const auto outcome = run_hybrid(codec_case(std::move(gradient)));
  // Then: each scale is its own block's absmax; -0.25 / 2 = -0.125 selects
  // code 62 and (0.0625 / 4) code 66 (reference words).
  const std::array<std::size_t, 8U> shown{0U,   254U, 255U, 256U,
                                          257U, 510U, 511U, 512U};
  constexpr std::array<std::uint8_t, 8U> first_codes{127U, 127U, 255U, 255U,
                                                     127U, 127U, 62U,  255U};
  constexpr std::array<std::uint8_t, 8U> second_codes{0U, 0U, 255U, 255U,
                                                      0U, 0U, 66U,  255U};
  constexpr std::array<std::uint32_t, 3U> first_scale{
      0x3f00'0000U, 0x4000'0000U, 0x4080'0000U};
  constexpr std::array<std::uint32_t, 3U> second_scale{
      0x3e80'0000U, 0x4080'0000U, 0x4180'0000U};
  constexpr std::array<std::uint32_t, 8U> parameter{
      0x3f80'0000U, 0x3f80'0000U, 0x3f55'5555U, 0x3f2a'aaaaU,
      0x3f80'0000U, 0x3f80'0000U, 0x3f8c'cccdU, 0x3f19'999aU};
  require_codes(pick<std::uint8_t>(outcome.first_code, shown), first_codes,
                "first_moment code");
  require_codes(pick<std::uint8_t>(outcome.second_code, shown), second_codes,
                "second_moment code");
  require_words(outcome.first_scale, first_scale, "first_moment scale");
  require_words(outcome.second_scale, second_scale, "second_moment scale");
  require_words(pick<float>(outcome.parameter, shown), parameter, "parameter");
}

TEST_CASE("Should keep an entirely frozen q8 block byte-identical when its "
          "blockmates update") {
  // Given: 512 elements where rows of 256 are cohorts 0 and 1, cohort 1
  // frozen, and block 1 holds arbitrary retained codes and scales.
  auto hybrid = codec_case(std::vector<float>(512U, 0.0F));
  hybrid.gradient[0U] = 1.0F;
  hybrid.gradient[300U] = 5.0F;
  for (std::size_t element = 256U; element < 512U; ++element) {
    hybrid.first_code[element] = static_cast<std::uint8_t>(element % 256U);
    hybrid.second_code[element] =
        static_cast<std::uint8_t>((element * 7U) % 256U);
    hybrid.parameter[element] = static_cast<float>(element);
  }
  hybrid.first_scale[1U] = 3.0F;
  hybrid.second_scale[1U] = 5.0F;
  hybrid.next_first_product = {0.0F, 0.0F};
  hybrid.next_second_product = {0.0F, 0.0F};
  hybrid.frozen = {0U, 1U};
  hybrid.scalars.cohort_layout = {
      .base = 0U, .divisor = 256U, .kind = port::CohortIndexKind::row};
  // When: only cohort 0 is active.
  const auto outcome = run_hybrid(hybrid);
  // Then: block 1 codes, scales and parameters keep their exact bytes;
  // block 0 encodes g = 1 at both endpoints (w' = 1 - 0.5 * 1 / 2 = 0.75).
  require_retained(outcome, hybrid, 256U);
  constexpr std::array<std::uint32_t, 2U> first_scale{0x3f80'0000U,
                                                      0x4040'0000U};
  constexpr std::array<std::uint32_t, 2U> second_scale{0x3f80'0000U,
                                                       0x40a0'0000U};
  require_words(outcome.first_scale, first_scale, "first_moment scale");
  require_words(outcome.second_scale, second_scale, "second_moment scale");
  const std::array<std::size_t, 2U> head{0U, 1U};
  constexpr std::array<std::uint8_t, 2U> head_first{255U, 127U};
  constexpr std::array<std::uint8_t, 2U> head_second{255U, 0U};
  constexpr std::array<std::uint32_t, 2U> head_parameter{0x3f40'0000U,
                                                         0x3f80'0000U};
  require_codes(pick<std::uint8_t>(outcome.first_code, head), head_first,
                "first_moment code");
  require_codes(pick<std::uint8_t>(outcome.second_code, head), head_second,
                "second_moment code");
  require_words(pick<float>(outcome.parameter, head), head_parameter,
                "parameter");
}

TEST_CASE("Should re-encode frozen members under the new block scale when a "
          "mixed q8 block updates") {
  // Given: one 256-element block, element-addressed cohorts, elements 0..127
  // frozen; small retained scales so the active moments set the new absmax.
  auto hybrid = codec_case(std::vector<float>(256U, 0.0F));
  for (std::size_t element = 0U; element < 256U; ++element) {
    hybrid.first_code[element] =
        static_cast<std::uint8_t>((element * 37U) % 256U);
    hybrid.second_code[element] =
        static_cast<std::uint8_t>((element * 11U) % 256U);
    hybrid.gradient[element] =
        static_cast<float>(static_cast<int>(element % 9U) - 4) * 0.0625F;
    hybrid.parameter[element] = 1.0F + (static_cast<float>(element) / 256.0F);
  }
  hybrid.first_code[5U] = 255U;
  hybrid.second_code[9U] = 255U;
  hybrid.first_scale = {0.001F};
  hybrid.second_scale = {1.0e-7F};
  hybrid.next_first_product = std::vector<float>(256U, 0.9F);
  hybrid.next_second_product = std::vector<float>(256U, 0.999F);
  hybrid.frozen = std::vector<std::uint8_t>(256U, 0U);
  for (std::size_t element = 0U; element < 128U; ++element) {
    hybrid.frozen[element] = 1U;
  }
  hybrid.scalars = {.learning_rate = 0.01F,
                    .beta_one = 0.9F,
                    .beta_two = 0.999F,
                    .optimizer_epsilon = 1.0e-8F,
                    .weight_decay = 0.1F,
                    .decays = true,
                    .cohort_layout = {.base = 0U,
                                      .divisor = 1U,
                                      .kind = port::CohortIndexKind::flat}};
  // When: the block decodes, updates its active half and re-encodes.
  const auto outcome = run_hybrid(hybrid);
  // Then: the complete-block reference result (digests over every element).
  CHECK(word_digest(outcome.parameter) ==
        "2858832691eb52b9f07fe1e6124988af1385ae3abbc1d7fa6c620b60d0e151a3");
  CHECK(kamerton::cryptography::sha256_hex(
            std::as_bytes(std::span(outcome.first_code))) ==
        "db3fb8a661c6426f34f89d8f8721fc052b1924765f7836b0eb803bbae705d61f");
  CHECK(kamerton::cryptography::sha256_hex(
            std::as_bytes(std::span(outcome.second_code))) ==
        "5552d3053cf30b82d6017053b8ea612fb9c273f21debd9aebaa95681c21b20db");
  constexpr std::array<std::uint32_t, 1U> first_scale{0x3cd3'b4cfU};
  constexpr std::array<std::uint32_t, 1U> second_scale{0x3883'446eU};
  require_words(outcome.first_scale, first_scale, "first_moment scale");
  require_words(outcome.second_scale, second_scale, "second_moment scale");
  const std::array<std::size_t, 6U> shown{0U, 5U, 127U, 128U, 200U, 255U};
  constexpr std::array<std::uint8_t, 6U> first_codes{85U, 169U, 113U,
                                                     36U, 38U,  55U};
  require_codes(pick<std::uint8_t>(outcome.first_code, shown), first_codes,
                "first_moment code");
}

} // namespace
