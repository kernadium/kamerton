#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../engine/engine_test_support.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace {

namespace optimizer = kamerton::hip::optimizer;
namespace support = kamerton::hip::engine::test_support;
using Kind = optimizer::OptimizerMomentKind;
using Shape = kamerton::configuration::TensorShape;

[[nodiscard]] Shape shape_for(std::size_t count) {
  return Shape(std::array<std::uint64_t, 1U>{count});
}

[[nodiscard]] std::vector<std::uint32_t> words(std::span<const float> values) {
  std::vector<std::uint32_t> result;
  for (const float value : values) {
    result.push_back(std::bit_cast<std::uint32_t>(value));
  }
  return result;
}

void expect_decode_refusal(Kind kind, const optimizer::Q8MomentStorage &state) {
  CHECK_THROWS_AS(static_cast<void>(optimizer::detail::decode_q8(kind, state)),
                  optimizer::OptimizerError);
}

TEST_CASE(
    "Should authenticate every active q8 word when codebooks are loaded") {
  // Given: independent signed and unsigned literal identities.
  struct Row final {
    Kind kind;
    std::string payload_sha256;
    std::string text_sha256;
  };
  const std::array rows{
      Row{.kind = Kind::first,
          .payload_sha256 = "e732639a65f497b4ad684bb166a4467708255edd5207757de8"
                            "b8f0c7e1fda89c",
          .text_sha256 = "8d19000f0cc78929216c4ffc3d0e6351471b707054fbe6184502c"
                         "b699ccf92e4"},
      Row{.kind = Kind::second,
          .payload_sha256 =
              "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274"
              "000998db5b821",
          .text_sha256 = "e4be7d5847ba0803396a6f0223d5c7a126fc33aeee94bd389f859"
                         "5d5d670b5ef"}};
  for (const auto &row : rows) {
    INFO("moment_kind=" << (row.kind == Kind::first ? "first" : "second"));
    // When: both canonical serializations are built without production
    // serialization.
    const auto &table = optimizer::detail::q8_codebook(row.kind);
    std::vector<std::byte> payload;
    std::string text;
    constexpr std::string_view hex = "0123456789abcdef";
    for (const std::uint32_t word : words(table)) {
      for (unsigned int byte = 0U; byte < 4U; ++byte) {
        payload.push_back(
            static_cast<std::byte>((word >> (byte * 8U)) & 0xffU));
      }
      for (unsigned int digit = 8U; digit > 0U; --digit) {
        text.push_back(hex[(word >> ((digit - 1U) * 4U)) & 0xfU]);
      }
      text.push_back('\n');
    }
    // Then: every word matches; only the signed table has a zero entry.
    support::expect(kamerton::cryptography::sha256_hex(payload) ==
                        row.payload_sha256,
                    "q8 codec known answer mismatch");
    support::expect(kamerton::cryptography::sha256_hex(
                        std::as_bytes(std::span(text))) == row.text_sha256,
                    "q8 codec known answer mismatch");
    support::expect(std::ranges::count(table, 0.0F) ==
                        (row.kind == Kind::first ? 1 : 0),
                    "q8 codec known answer mismatch");
    for (std::size_t index = 1U; index < table.size(); ++index) {
      CAPTURE(index);
      support::expect(table[index - 1U] < table[index],
                      "q8 codec known answer mismatch");
    }
  }
  const auto &signed_table = optimizer::detail::q8_codebook(Kind::first);
  support::expect(std::bit_cast<std::uint32_t>(signed_table[0U]) ==
                      0xbf7e'3333U,
                  "q8 codec known answer mismatch");
  support::expect(std::bit_cast<std::uint32_t>(signed_table[127U]) == 0U,
                  "q8 codec known answer mismatch");
  support::expect(std::bit_cast<std::uint32_t>(signed_table[254U]) ==
                      0x3f7e'3333U,
                  "q8 codec known answer mismatch");
  support::expect(signed_table[255U] == 1.0F, "q8 codec known answer mismatch");
}

TEST_CASE("Should match active q8 codes and words when scale-one values are "
          "encoded") {
  // Given: active scale-one KATs, including both signs of signed zero.
  const std::vector<float> first{-1.0F, -0.5F,   -0.1F, -0.01F, -0.0001F, -0.0F,
                                 0.0F,  0.0001F, 0.01F, 0.1F,   0.5F,     1.0F};
  const std::vector<float> second{0.0F,  1.0e-8F, 1.0e-6F, 1.0e-4F,
                                  0.01F, 0.1F,    0.5F,    1.0F};
  // When: each producer encodes its original moments.
  const auto signed_state =
      optimizer::detail::encode_q8(Kind::first, first, shape_for(first.size()));
  const auto unsigned_state = optimizer::detail::encode_q8(
      Kind::second, second, shape_for(second.size()));
  // Then: expected data are literals, not production codec output reused as an
  // oracle.
  support::expect(std::ranges::equal(signed_state.moment_code(),
                                     std::array<std::uint8_t, 12U>{
                                         0U, 35U, 64U, 96U, 120U, 127U, 127U,
                                         134U, 158U, 190U, 219U, 255U}),
                  "q8 codec known answer mismatch");
  support::expect(
      std::ranges::equal(
          unsigned_state.moment_code(),
          std::array<std::uint8_t, 8U>{0U, 0U, 2U, 14U, 62U, 126U, 183U, 255U}),
      "q8 codec known answer mismatch");
  support::expect(words(signed_state.moment_scale()) ==
                      std::vector<std::uint32_t>{0x3f80'0000U},
                  "q8 codec known answer mismatch");
  support::expect(words(unsigned_state.moment_scale()) ==
                      std::vector<std::uint32_t>{0x3f80'0000U},
                  "q8 codec known answer mismatch");
  support::expect(
      words(optimizer::detail::decode_q8(Kind::first, signed_state)) ==
          std::vector<std::uint32_t>{0xbf7e'3333U, 0xbf00'3333U, 0xbdc9'eb85U,
                                     0xbc1f'3b64U, 0xb8ba'1f4bU, 0U, 0U,
                                     0x38ba'1f4bU, 0x3c1f'3b64U, 0x3dc9'eb85U,
                                     0x3f00'3333U, 0x3f80'0000U},
      "q8 codec known answer mismatch");
  support::expect(
      words(optimizer::detail::decode_q8(Kind::second, unsigned_state)) ==
          std::vector<std::uint32_t>{0x336c'3924U, 0x336c'3924U, 0x3550'0998U,
                                     0x38c5'eb31U, 0x3c21'8937U, 0x3dcb'5c29U,
                                     0x3efe'9999U, 0x3f80'0000U},
      "q8 codec known answer mismatch");
}

TEST_CASE("Should select the lower code when a q8 midpoint ties") {
  // Given: exact binary32 midpoints and endpoint one, from the independent
  // canonical KAT.
  for (const auto kind : {Kind::first, Kind::second}) {
    INFO("moment_kind=" << (kind == Kind::first ? "first" : "second"));
    const auto midpoint = kind == Kind::first ? 0x3f05'9999U : 0x3df8'0000U;
    const std::array values{std::bit_cast<float>(midpoint), 1.0F};
    // When: normalized binary64 distances tie.
    const auto state =
        optimizer::detail::encode_q8(kind, values, shape_for(values.size()));
    // Then: the lower numeric byte wins, not round-to-even code numbering.
    support::expect(state.moment_code()[0U] ==
                        (kind == Kind::first ? 220U : 129U),
                    "q8 codec known answer mismatch");
  }
}

TEST_CASE("Should preserve positive-minimum q8 and actual-scale zero semantics "
          "when HOST blocks encode and decode") {
  // Given: independently stated scale/zero-product words, including
  // scales below the table minimum and normal/subnormal decode underflow.
  constexpr std::array<std::array<std::uint32_t, 2U>, 6U> rows{
      {{0U, 0U},
       {0x3300'0000U, 0x26ec'3924U},
       {0x336c'3924U, 0x2759'f967U},
       {0x3f80'0000U, 0x336c'3924U},
       {0x0080'0000U, 0U},
       {1U, 0U}}};
  for (const auto &row : rows) {
    CAPTURE(row[0U]);
    const std::array values{0.0F, std::bit_cast<float>(row[0U])};
    // When: the production producer/consumer traverse a zero and its absmax.
    const auto state = optimizer::detail::encode_q8(Kind::second, values,
                                                    shape_for(values.size()));
    // Then: only actual zero scale denotes a zero block; no decoded-positive
    // promise substitutes for the required one-R32 multiplication.
    CHECK(words(state.moment_scale()) == std::vector<std::uint32_t>{row[0U]});
    CHECK(state.moment_code()[0U] == 0U);
    CHECK(state.moment_code()[1U] == (row[0U] == 0U ? 0U : 255U));
    CHECK(words(optimizer::detail::decode_q8(Kind::second, state)) ==
          std::vector<std::uint32_t>{row[1U], row[0U]});
  }
  // Given: scale one and representable values bracketing the exact 0/1
  // midpoint (the midpoint itself is not representable in binary32).
  constexpr std::array<std::array<std::uint32_t, 2U>, 4U> boundary{
      {{0U, 0U}, {0x336c'3924U, 0U}, {0x344c'02ceU, 0U}, {0x344c'02cfU, 1U}}};
  for (const auto &row : boundary) {
    const std::array values{std::bit_cast<float>(row[0U]), 1.0F};
    // When: the production operation below consumes the stated input.
    // Then: ordinary nearest selection chooses the independently stated
    // byte without a special positive-value floor.
    const auto state = optimizer::detail::encode_q8(Kind::second, values,
                                                    shape_for(values.size()));
    CHECK(state.moment_code()[0U] == row[1U]);
    CHECK(state.moment_code()[1U] == 255U);
  }
  // Given: the independently constructed input above.
  // When: code 0, code 1 and an endpoint decode at smallest normal scale.
  const auto tiny = optimizer::detail::OptimizerStateAccess::q8(
      {0U, 1U, 255U}, {std::bit_cast<float>(0x0080'0000U)}, shape_for(3U));
  // Then: positive table words can produce zero or subnormal products.
  CHECK(words(optimizer::detail::decode_q8(Kind::second, tiny)) ==
        std::vector<std::uint32_t>{0U, 3U, 0x0080'0000U});
}

TEST_CASE("Should change only unsigned code zero when active codebooks load") {
  // Given: the independent active digest and original construction digest.
  const auto &table = optimizer::detail::q8_codebook(Kind::second);
  auto bits = words(table);
  CHECK(bits[0U] == 0x336c'3924U);
  CHECK(std::ranges::all_of(table, [](float value) { return value > 0.0F; }));
  // When: every word is serialized little-endian, then only code 0 is restored.
  const auto payload = [](const auto &entries) {
    std::vector<std::byte> bytes;
    for (const auto word : entries) {
      for (unsigned int byte = 0U; byte < 4U; ++byte) {
        bytes.push_back(static_cast<std::byte>((word >> (byte * 8U)) & 0xffU));
      }
    }
    return bytes;
  };
  // Then: the active digest binds all words and the other 255 match provenance.
  CHECK(kamerton::cryptography::sha256_hex(payload(bits)) ==
        "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821");
  bits[0U] = 0U;
  CHECK(kamerton::cryptography::sha256_hex(payload(bits)) ==
        "305f002cc11278fb769d13b25b9fd0c7c83c8402c40a878fe086f4039fde6398");
}

TEST_CASE("Should retain producer scales when negative-absmax and subnormal "
          "moments are encoded") {
  // Given: q8 subnormal producer KATs and the asymmetric signed negative
  // endpoint.
  struct Row final {
    std::string_view identity;
    std::array<std::uint32_t, 3U> input;
    std::array<std::uint8_t, 3U> codes;
    std::uint32_t scale;
  };
  constexpr std::array rows{Row{.identity = "subnormal_zero_selection",
                                .input = {1U, 0x8000'0001U, 0x006c'e3eeU},
                                .codes = {127U, 127U, 255U},
                                .scale = 0x006c'e3eeU},
                            Row{.identity = "subnormal_double_rounding",
                                .input = {9U, 0x8000'0009U, 0x4fU},
                                .codes = {191U, 63U, 255U},
                                .scale = 0x4fU},
                            Row{.identity = "negative_absmax",
                                .input = {0xbf80'0000U, 0U, 0x8000'0000U},
                                .codes = {0U, 127U, 127U},
                                .scale = 0x3f80'0000U}};
  for (const auto &row : rows) {
    CAPTURE(row.identity);
    std::vector<float> values;
    values.reserve(row.input.size());
    for (const auto word : row.input) {
      values.push_back(std::bit_cast<float>(word));
    }
    // When: original producer values are encoded, then structurally decoded.
    const auto state = optimizer::detail::encode_q8(Kind::first, values,
                                                    shape_for(values.size()));
    const auto decoded = optimizer::detail::decode_q8(Kind::first, state);
    // Then: producer bytes/scales survive even when decode/re-encode is not an
    // identity.
    support::expect(std::ranges::equal(state.moment_code(), row.codes),
                    "q8 codec known answer mismatch");
    support::expect(std::bit_cast<std::uint32_t>(state.moment_scale()[0U]) ==
                        row.scale,
                    "q8 codec known answer mismatch");
    support::expect(decoded.size() == values.size(),
                    "q8 codec known answer mismatch");
  }
  const auto negative =
      optimizer::detail::OptimizerStateAccess::q8({0U}, {1.0F}, shape_for(1U));
  support::expect(words(optimizer::detail::decode_q8(Kind::first, negative)) ==
                      std::vector<std::uint32_t>{0xbf7e'3333U},
                  "q8 codec known answer mismatch");
  // Structural validity does not claim complete encoder-image membership.
  const auto tiny = optimizer::detail::OptimizerStateAccess::q8(
      {0U, 255U}, {std::bit_cast<float>(1U)}, shape_for(2U));
  support::expect(words(optimizer::detail::decode_q8(Kind::first, tiny)) ==
                      std::vector<std::uint32_t>{0x8000'0001U, 1U},
                  "q8 codec known answer mismatch");
}

TEST_CASE("Should retain canonical codes and scales when zero and partial "
          "blocks are encoded") {
  // Given: signed zero or unit tensors around every block boundary.
  for (const std::size_t count : {1U, 255U, 256U, 257U, 4097U}) {
    CAPTURE(count);
    for (const auto kind : {Kind::first, Kind::second}) {
      INFO("moment_kind=" << (kind == Kind::first ? "first" : "second"));
      for (const float value : {-0.0F, 1.0F}) {
        CAPTURE(value);
        const std::vector values(count, value);
        // When: each tensor-local block is encoded independently.
        const auto state =
            optimizer::detail::encode_q8(kind, values, shape_for(count));
        // Then: the partial block participates and zero has only its canonical
        // spelling.
        support::expect(state.moment_scale().size() == (count + 255U) / 256U,
                        "q8 codec known answer mismatch");
        const auto zero = kind == Kind::first ? 127U : 0U;
        const auto expected_code = value == 0.0F ? zero : 255U;
        support::expect(std::ranges::all_of(state.moment_code(),
                                            [expected_code](auto code) {
                                              return code == expected_code;
                                            }),
                        "q8 codec known answer mismatch");
        support::expect(
            std::ranges::all_of(state.moment_scale(),
                                [value](float scale) {
                                  return std::bit_cast<std::uint32_t>(scale) ==
                                         (value == 0.0F ? 0U : 0x3f80'0000U);
                                }),
            "q8 codec known answer mismatch");
      }
    }
  }
}

TEST_CASE("Should apply the exact q8 threshold when tensor kind and element "
          "count are checked") {
  // Given: matrix counts immediately around 4096 and a same-size normalization
  // vector.
  namespace config = kamerton::configuration;
  constexpr auto hybrid = config::OptimizerVariant::hybrid_blockwise_adamw8bit;
  for (const std::uint64_t count : {4095U, 4096U, 4097U}) {
    CAPTURE(count);
    const config::ParameterShapeDescriptor matrix(
        config::ParameterName("output_projection.weight"),
        Shape(std::array<std::uint64_t, 2U>{1U, count}),
        config::ParameterKind::matrix_weight,
        config::GraphParameterRole::output_projection_weight, std::nullopt);
    // When: optimizer::detail::q8_eligible exercises the stated case inputs.
    // Then: eligibility follows tensor-local kind and count, not layer
    // naming.
    CHECK(optimizer::detail::q8_eligible(hybrid, matrix) == (count >= 4096U));
    CHECK_FALSE(optimizer::detail::q8_eligible(
        config::OptimizerVariant::adamw32, matrix));
  }
  const config::ParameterShapeDescriptor vector(
      config::ParameterName("final_normalization.normalization_scale"),
      shape_for(4096U), config::ParameterKind::normalization_scale,
      config::GraphParameterRole::final_normalization_scale, std::nullopt);
  CHECK_FALSE(optimizer::detail::q8_eligible(hybrid, vector));
}

TEST_CASE("Should refuse decoding when q8 scales endpoints or extents are "
          "malformed") {
  // Given: malformed persisted blocks for both first/second moment roles.
  for (const auto kind : {Kind::first, Kind::second}) {
    INFO("moment_kind=" << (kind == Kind::first ? "first" : "second"));
    for (const float scale :
         {-0.0F, -1.0F, std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::quiet_NaN()}) {
      const auto scale_bits = std::bit_cast<std::uint32_t>(scale);
      CAPTURE(scale_bits);
      const auto state = optimizer::detail::OptimizerStateAccess::q8(
          {255U}, {scale}, shape_for(1U));
      // When: expect_decode_refusal exercises the stated case inputs.
      expect_decode_refusal(kind, state);
    }
    std::size_t malformed_record_index = 0U;
    for (const auto &state :
         {optimizer::detail::OptimizerStateAccess::q8({128U}, {0.0F},
                                                      shape_for(1U)),
          optimizer::detail::OptimizerStateAccess::q8({220U}, {1.0F},
                                                      shape_for(1U)),
          optimizer::detail::OptimizerStateAccess::q8({255U}, {},
                                                      shape_for(1U)),
          optimizer::detail::OptimizerStateAccess::q8({255U}, {1.0F},
                                                      shape_for(2U))}) {
      CAPTURE(malformed_record_index);
      expect_decode_refusal(kind, state);
      ++malformed_record_index;
    }
  }
  const std::array negative{-1.0F};
  // Then: no partially decoded values escape.
  CHECK_THROWS_AS(static_cast<void>(optimizer::detail::encode_q8(
                      Kind::second, negative, shape_for(1U))),
                  optimizer::OptimizerError);
}

[[nodiscard]] std::uint8_t
linear_nearest_code(float value, const std::array<float, 256U> &codebook) {
  const double exact_value = static_cast<double>(value);
  std::uint8_t nearest = 0U;
  const double first_diff = static_cast<double>(codebook.front()) - exact_value;
  double nearest_distance = first_diff < 0.0 ? -first_diff : first_diff;
  for (std::uint16_t code = 1U; code <= 255U; ++code) {
    const double diff = static_cast<double>(codebook[code]) - exact_value;
    const double distance = diff < 0.0 ? -diff : diff;
    if (distance < nearest_distance) {
      nearest = static_cast<std::uint8_t>(code);
      nearest_distance = distance;
    }
  }
  return nearest;
}

TEST_CASE("Should preserve strictly ascending codebooks without negative zero "
          "when authenticated tables are inspected") {
  // Given: both authenticated q8 codebooks (signed first and unsigned second).
  const auto &signed_table = optimizer::detail::q8_codebook(Kind::first);
  const auto &unsigned_table = optimizer::detail::q8_codebook(Kind::second);

  // When: codebook entries are audited across all 256 codes.
  // Then: each table is strictly ascending and none of its words is -0.
  for (const auto kind : {Kind::first, Kind::second}) {
    CAPTURE(static_cast<unsigned>(kind));
    const auto &table = optimizer::detail::q8_codebook(kind);
    CHECK(std::bit_cast<std::uint32_t>(table.front()) != 0x8000'0000U);
    for (std::size_t index = 1U; index < table.size(); ++index) {
      CAPTURE(index);
      CHECK(table[index - 1U] < table[index]);
      CHECK(std::bit_cast<std::uint32_t>(table[index]) != 0x8000'0000U);
    }
  }

  // Their distinguished entries still have different, exact encodings.
  CHECK(std::bit_cast<std::uint32_t>(signed_table[127U]) == 0x0000'0000U);
  CHECK(std::bit_cast<std::uint32_t>(unsigned_table[0U]) == 0x336c'3924U);

  // Then: encoding signed zero (-0.0F and +0.0F) yields canonical zero codes.
  const std::array neg_zero_val{-0.0F};
  const std::array pos_zero_val{0.0F};
  const auto neg_zero_first =
      optimizer::detail::encode_q8(Kind::first, neg_zero_val, shape_for(1U));
  const auto pos_zero_first =
      optimizer::detail::encode_q8(Kind::first, pos_zero_val, shape_for(1U));
  CHECK(neg_zero_first.moment_code().front() == 127U);
  CHECK(pos_zero_first.moment_code().front() == 127U);
  CHECK(std::bit_cast<std::uint32_t>(neg_zero_first.moment_scale().front()) ==
        0x0000'0000U);
  CHECK(std::bit_cast<std::uint32_t>(pos_zero_first.moment_scale().front()) ==
        0x0000'0000U);

  const auto neg_zero_second =
      optimizer::detail::encode_q8(Kind::second, neg_zero_val, shape_for(1U));
  const auto pos_zero_second =
      optimizer::detail::encode_q8(Kind::second, pos_zero_val, shape_for(1U));
  CHECK(neg_zero_second.moment_code().front() == 0U);
  CHECK(pos_zero_second.moment_code().front() == 0U);
  CHECK(std::bit_cast<std::uint32_t>(neg_zero_second.moment_scale().front()) ==
        0x0000'0000U);
  CHECK(std::bit_cast<std::uint32_t>(pos_zero_second.moment_scale().front()) ==
        0x0000'0000U);
}

TEST_CASE(
    "Should match linear and binary q8 search identically when exact hits "
    "ties and edge values are checked") {
  // Given: both authenticated q8 codebooks.
  const auto &signed_table = optimizer::detail::q8_codebook(Kind::first);
  const auto &unsigned_table = optimizer::detail::q8_codebook(Kind::second);

  // When: exact codebook entries, ties, edge cases and dense float ranges are
  // evaluated.
  for (const auto kind : {Kind::first, Kind::second}) {
    const auto &table = optimizer::detail::q8_codebook(kind);

    // Then: exact hits on every code (0..255) match between linear and binary
    // search.
    for (std::uint32_t code = 0U; code < 256U; ++code) {
      CAPTURE(code);
      const float val = table[code];
      const auto linear = linear_nearest_code(val, table);
      const auto binary_host = optimizer::detail::nearest_code(val, table);
      CHECK(linear == static_cast<std::uint8_t>(code));
      CHECK(binary_host == static_cast<std::uint8_t>(code));
    }

    // Then: adjacent midpoints (exact ties and perturbed ties) match.
    for (std::size_t index = 0U; index < 255U; ++index) {
      CAPTURE(index);
      const double low_val = static_cast<double>(table[index]);
      const double high_val = static_cast<double>(table[index + 1U]);
      const double mid_exact = (low_val + high_val) * 0.5;
      const float mid_f = static_cast<float>(mid_exact);

      CHECK(linear_nearest_code(mid_f, table) ==
            optimizer::detail::nearest_code(mid_f, table));

      const float lower_f = static_cast<float>(mid_exact - 1.0e-7);
      CHECK(linear_nearest_code(lower_f, table) ==
            optimizer::detail::nearest_code(lower_f, table));
      CHECK(optimizer::detail::nearest_code(lower_f, table) ==
            static_cast<std::uint8_t>(index));

      const float upper_f = static_cast<float>(mid_exact + 1.0e-7);
      CHECK(linear_nearest_code(upper_f, table) ==
            optimizer::detail::nearest_code(upper_f, table));
      CHECK(optimizer::detail::nearest_code(upper_f, table) ==
            static_cast<std::uint8_t>(index + 1U));
    }

    // Then: edge cases: large values beyond codebook, NaN, and signed zero.
    const float large_pos = 1.0e10F;
    const float large_neg = -1.0e10F;
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const float pos_zero = 0.0F;
    const float neg_zero = -0.0F;

    CHECK(linear_nearest_code(large_pos, table) == 255U);
    CHECK(optimizer::detail::nearest_code(large_pos, table) == 255U);

    CHECK(linear_nearest_code(large_neg, table) == 0U);
    CHECK(optimizer::detail::nearest_code(large_neg, table) == 0U);

    CHECK(linear_nearest_code(nan_val, table) == 0U);
    CHECK(optimizer::detail::nearest_code(nan_val, table) == 0U);

    CHECK(linear_nearest_code(pos_zero, table) ==
          linear_nearest_code(neg_zero, table));
    CHECK(optimizer::detail::nearest_code(pos_zero, table) ==
          optimizer::detail::nearest_code(neg_zero, table));
  }

  // Then: across dense uniform samples in [-2.0, 2.0], linear and binary match
  // 100%.
  for (int step = -2000; step <= 2000; ++step) {
    const float val = static_cast<float>(step) * 0.001F;
    CHECK(linear_nearest_code(val, signed_table) ==
          optimizer::detail::nearest_code(val, signed_table));
    if (val >= 0.0F) {
      CHECK(linear_nearest_code(val, unsigned_table) ==
            optimizer::detail::nearest_code(val, unsigned_table));
    }
  }
}

} // namespace
