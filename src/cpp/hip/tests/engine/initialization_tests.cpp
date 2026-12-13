#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "engine_test_support.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/determinism/strict_scalar_math.hpp"
#include "kamerton/hip/engine/engine.hpp"

namespace engine = kamerton::hip::engine;
namespace support = kamerton::hip::engine::test_support;
namespace determinism = kamerton::determinism;

namespace {

[[nodiscard]] std::uint32_t
parameter_bits(const engine::InitializedEngine &initialized,
               std::string_view name) {
  const engine::ParameterRegistryEntry *entry =
      initialized.parameter_registry().find(name);
  support::expect(entry != nullptr, "initialized parameter is missing");
  support::expect(entry->tensor().values().size() == 1U,
                  "tiny parameter has the wrong extent");
  return std::bit_cast<std::uint32_t>(entry->tensor().values().front());
}

TEST_CASE(
    "Should match known answer rows when strict scalar math is exercised") {
  // Given: the current runtime and retained boundary rows for execution math.
  constexpr std::array<std::pair<std::int32_t, std::uint32_t>, 7U> scales{{
      {1, 0x3f80'0000U},
      {2, 0x3f35'04f3U},
      {3, 0x3f13'cd3aU},
      {7, 0x3ec1'848fU},
      {512, 0x3d35'04f3U},
      {100'000'000, 0x38d1'b717U},
      {2'147'483'647, 0x37b5'04f3U},
  }};

  // When: the provider battery, CORE-MATH logarithm, and exact scales run.
  const bool admitted = determinism::strict_scalar_semantics_supported();

  // Then: every retained bit pattern agrees with the frozen contract.
  support::expect(admitted, "strict scalar provider was not admitted");
  support::expect(std::bit_cast<std::uint32_t>(determinism::strict_logarithm(
                      std::bit_cast<float>(0x3f35'04f3U))) == 0xbeb1'7219U,
                  "CORE-MATH logarithm row changed");
  for (const auto &[input, expected] : scales) {
    support::expect(std::bit_cast<std::uint32_t>(
                        determinism::inverse_square_root(input)) == expected,
                    "inverse-square-root row changed");
  }
  support::expect(
      std::bit_cast<std::uint32_t>(determinism::multiply_positive_normal(
          std::bit_cast<float>(0x3f35'04f3U),
          std::bit_cast<float>(0x3ee4'f92eU))) == 0x3ea1'e89bU,
      "positive-normal scale product changed");
}

TEST_CASE("Should preserve mantissa carry-out when strict scalar scale values "
          "are multiplied") {
  // Given: two positive normal factors whose exact significand product
  // (2^47 - 2) carries into the next binary32 exponent when rounded to 2.0f.
  const float just_above_one = std::bit_cast<float>(0x3f80'0001U);
  const float two_below_two = std::bit_cast<float>(0x3fff'fffeU);

  // When: strict parameter-scale multiplication evaluates the carry-out pair.
  const float carry_out =
      determinism::multiply_positive_normal(just_above_one, two_below_two);

  // Then: carry-out rounds to exact 2.0f.
  CHECK(std::bit_cast<std::uint32_t>(carry_out) == 0x4000'0000U);
}

TEST_CASE("Should refuse non-positive non-normal and out-of-range inputs when "
          "strict scalar scale math runs") {
  // Given: invalid non-positive integers, non-positive or non-normal scale
  // factors, and pairs whose exact product overflows or underflows normal fp32.
  const float subnormal = std::bit_cast<float>(0x0000'0001U);
  const std::array<std::int32_t, 2U> invalid_counts{0, -4};
  const std::array<std::pair<float, float>, 7U> invalid_factors{{
      {-1.0F, 1.0F},
      {1.0F, 0.0F},
      {subnormal, 1.0F},
      {std::numeric_limits<float>::infinity(), 1.0F},
      {std::numeric_limits<float>::quiet_NaN(), 1.0F},
      {std::numeric_limits<float>::max(), 2.0F},
      {std::numeric_limits<float>::min(), 0.5F},
  }};

  // When: strict parameter-scale helpers evaluate each invalid input.
  // Then: every invalid or out-of-range domain refuses with
  // StrictScalarMathError.
  for (const std::int32_t count : invalid_counts) {
    CHECK_THROWS_AS(static_cast<void>(determinism::inverse_square_root(count)),
                    determinism::StrictScalarMathError);
  }
  for (const auto &[left, right] : invalid_factors) {
    CHECK_THROWS_AS(
        static_cast<void>(determinism::multiply_positive_normal(left, right)),
        determinism::StrictScalarMathError);
  }
}

TEST_CASE("Should preserve streaming identity when sha256 is chunked") {
  // Given: the standard three-byte SHA-256 message split across two chunks.
  const std::array<std::byte, 3U> message{std::byte{'a'}, std::byte{'b'},
                                          std::byte{'c'}};
  kamerton::cryptography::Sha256 digest;

  // When: the exact bytes are streamed and finalized twice.
  digest.update(std::span(message).first<1U>());
  digest.update(std::span(message).subspan<1U>());
  const std::string first = digest.finalize_hex();
  const std::string second = digest.finalize_hex();

  // Then: finalization is repeatable and matches the published SHA-256 row.
  constexpr std::string_view expected =
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
  support::expect(first == expected, "incremental SHA-256 changed");
  support::expect(second == expected, "SHA-256 finalization consumed state");
  support::expect(first == kamerton::cryptography::sha256_hex(message),
                  "one-shot and streaming SHA-256 disagree");

  std::array<std::byte, 130U> multi_block{};
  for (std::size_t index = 0U; index < multi_block.size(); ++index) {
    multi_block[index] = static_cast<std::byte>(index % 251U);
  }
  kamerton::cryptography::Sha256 chunked;
  chunked.update(std::span(multi_block).first(13U));
  chunked.update(std::span(multi_block).subspan(13U, 51U));
  chunked.update(std::span(multi_block).subspan(64U, 1U));
  chunked.update(std::span(multi_block).subspan(65U));
  support::expect(chunked.finalize_hex() ==
                      kamerton::cryptography::sha256_hex(multi_block),
                  "streaming SHA-256 block transition changed");
}

TEST_CASE("Should publish complete graph order when an engine is initialized") {
  // Given: an authenticated one-wide, one-block configuration with seed zero.
  const kamerton::configuration::AdmittedConfiguration configuration =
      support::tiny_configuration();

  // When: initialization privately materializes the complete generation.
  const engine::InitializedEngine initialized =
      engine::initialize(configuration, support::initialization(0U));

  // Then: graph order, exact matrix bits, constants, and identity are pinned.
  constexpr std::array<std::string_view, 8U> expected_names{
      "input_projection.weight",
      "blocks.00000000.normalization_scale",
      "blocks.00000000.up_projection.weight",
      "blocks.00000000.gate_projection.weight",
      "blocks.00000000.down_projection.weight",
      "final_normalization.normalization_scale",
      "output_projection.weight",
      "output_projection.bias",
  };
  support::expect(initialized.parameter_registry().entries().size() ==
                      expected_names.size(),
                  "initialized registry has the wrong count");
  for (std::size_t index = 0U; index < expected_names.size(); ++index) {
    const engine::ParameterRegistryEntry &entry =
        initialized.parameter_registry().entries()[index];
    support::expect(entry.canonical_name() == expected_names[index],
                    "initialized registry order changed");
    const auto view = entry.tensor().view();
    const auto &descriptor = view.descriptor();
    support::expect(
        descriptor.shape() == entry.shape() &&
            descriptor.storage_offset_elements() == 0U &&
            descriptor.storage_extent_elements() ==
                entry.tensor().values().size() &&
            descriptor.transform().is_identity() &&
            descriptor.element_data_type() ==
                kamerton::contracts::ElementDataType::binary32 &&
            descriptor.view_class() == kamerton::contracts::TensorViewClass::
                                           contiguous_zero_offset_row_major,
        "initialized parameter lost its complete contiguous tensor descriptor");
  }
  support::expect(parameter_bits(initialized, "input_projection.weight") ==
                      0xbe9e'2d6bU,
                  "input projection initialization changed");
  support::expect(
      parameter_bits(initialized, "blocks.00000000.up_projection.weight") ==
          0xbf21'9f10U,
      "up projection initialization changed");
  support::expect(
      parameter_bits(initialized, "blocks.00000000.gate_projection.weight") ==
          0x3f98'6b26U,
      "gate projection initialization changed");
  support::expect(
      parameter_bits(initialized, "blocks.00000000.down_projection.weight") ==
          0xbeab'1eabU,
      "down projection initialization changed");
  support::expect(parameter_bits(initialized, "output_projection.weight") ==
                      0x3f7a'c237U,
                  "output projection initialization changed");
  support::expect(
      parameter_bits(initialized, "blocks.00000000.normalization_scale") ==
          0x3f80'0000U,
      "normalization scale is not exact one");
  support::expect(parameter_bits(initialized, "output_projection.bias") == 0U,
                  "output bias is not positive zero");
  support::expect(
      initialized.parameter_generation_identity().value() ==
          "b4ce620ba9ffc6f93c9601d17ed6dcadbedd69e9e38953e942edc925b48a5bab",
      "parameter generation identity changed");
}

TEST_CASE(
    "Should refuse noncanonical text when generation identity is parsed") {
  // Given: an uppercase spelling of an otherwise valid SHA-256 identity.
  const std::string uppercase(64U, 'A');

  // When: the generation-identity boundary parses that spelling.
  // Then: the exact typed refusal is returned.
  support::expect_engine_error(
      [&uppercase] {
        static_cast<void>(engine::ParameterGenerationIdentity(uppercase));
      },
      engine::EngineErrorCode::invalid_parameter_generation_identity,
      "uppercase parameter generation identity was admitted");
}

TEST_CASE("Should preserve shared values when output bias is disabled") {
  // Given: otherwise identical authenticated configurations for both heads.
  const auto biased_configuration = support::tiny_configuration(true);
  const auto biasless_configuration = support::tiny_configuration(false);

  // When: each complete parameter generation is initialized independently.
  const engine::InitializedEngine biased =
      engine::initialize(biased_configuration, support::initialization(0U));
  const engine::InitializedEngine biasless =
      engine::initialize(biasless_configuration, support::initialization(0U));

  // Then: only the optional bias is absent and every shared value is exact.
  support::expect(biased.parameter_registry().entries().size() == 8U,
                  "biased registry count changed");
  support::expect(biasless.parameter_registry().entries().size() == 7U,
                  "biasless registry count changed");
  support::expect(
      biasless.parameter_registry().find("output_projection.bias") == nullptr,
      "biasless registry contains an output bias");
  for (const engine::ParameterRegistryEntry &entry :
       biasless.parameter_registry().entries()) {
    const engine::ParameterRegistryEntry *matching =
        biased.parameter_registry().find(entry.canonical_name());
    support::expect(matching != nullptr,
                    "biased registry lost a shared parameter");
    support::expect(std::ranges::equal(entry.tensor().values(),
                                       matching->tensor().values()),
                    "output-bias choice changed shared parameter bits");
  }
}

} // namespace
