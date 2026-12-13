#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../test/current_golden_test_support.hpp"
#include "../../../test/test_assertion_support.hpp"
#include "kamerton/dtypes/element_data_type.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::tensorpack::test_support {

using kamerton::test::execute_data_driven_case;
using kamerton::test::expect;

inline constexpr ResourceBudget test_budget{
    .maximum_file_bytes = 1U << 20U,
    .maximum_tensor_count = 32U,
    .maximum_total_payload_bytes = 1U << 18U,
};

template <typename Operation>
inline void expect_format_error(Operation &&operation,
                                std::string_view message) {
  kamerton::test::expect_throws<TensorPackFormatError>(
      std::forward<Operation>(operation), message);
}

[[nodiscard]] inline std::array<TensorRecord, 2U>
two_uint8_records(std::string first_name, std::byte first_byte,
                  std::string second_name, std::byte second_byte) {
  return {TensorRecord(std::move(first_name),
                       dtypes::ElementDataType::unsigned8, {1U}, {first_byte}),
          TensorRecord(std::move(second_name),
                       dtypes::ElementDataType::unsigned8, {1U},
                       {second_byte})};
}

inline void
expect_rehashed_read_failure(std::span<const std::byte> encoded,
                             std::string_view message,
                             std::string_view selected_name = {},
                             const ResourceBudget &budget = test_budget) {
  expect_format_error(
      [encoded, selected_name, budget] {
        const auto digest = hash_tensor_pack(encoded);
        if (selected_name.empty()) {
          static_cast<void>(read_tensor_pack(encoded, digest, budget));
        } else {
          static_cast<void>(
              read_tensor_pack(encoded, digest, selected_name, budget));
        }
      },
      message);
}

inline const artifacts::ArtifactPayload &retained_fixture() {
  static const auto fixture = [] {
    const auto manifest =
        current_golden_test_support::case_manifest(".", "2b", "fp32");
    return current_golden_test_support::case_artifact(".", manifest,
                                                      "logical_target");
  }();
  return fixture;
}

inline const std::string &retained_sha256() {
  return retained_fixture().reference().sha256();
}

inline std::vector<std::byte> read_retained_bytes() {
  const auto &fixture = retained_fixture();
  return {fixture.bytes().begin(), fixture.bytes().end()};
}

} // namespace kamerton::tensorpack::test_support

namespace kamerton::tensorpack::test_aliases {
namespace dtypes = kamerton::dtypes;
namespace tensorpack = kamerton::tensorpack;
namespace support = kamerton::tensorpack::test_support;
using support::execute_data_driven_case;
using support::expect;
using support::expect_format_error;
using support::expect_rehashed_read_failure;
using support::read_retained_bytes;
using support::retained_sha256;
using support::test_budget;
using support::two_uint8_records;
} // namespace kamerton::tensorpack::test_aliases
