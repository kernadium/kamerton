#pragma once

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "kamerton/contracts/protocol/json.hpp"
#include "test_assertion_support.hpp"

namespace kamerton::test::q8_hard_cases {

namespace json = ::kamerton::contracts::protocol::detail;

[[nodiscard]] inline std::string resolve_fixture_path() {
  const std::filesystem::path fixture{KAMERTON_Q8_HARD_CASE_FIXTURE};
  std::error_code error;
  const auto resolved = std::filesystem::canonical(fixture, error);
  if (error || resolved != fixture ||
      !std::filesystem::is_regular_file(resolved, error) || error) {
    throw std::runtime_error("invalid or missing Q8 hard-case fixture: " +
                             fixture.string());
  }
  return fixture.string();
}

[[nodiscard]] inline std::uint32_t parse_hex_u32(std::string_view hex) {
  std::uint32_t value = 0U;
  for (const char character : hex) {
    value <<= 4U;
    if (character >= '0' && character <= '9') {
      value |= static_cast<std::uint32_t>(character - '0');
    } else if (character >= 'a' && character <= 'f') {
      value |= static_cast<std::uint32_t>(character - 'a' + 10);
    } else if (character >= 'A' && character <= 'F') {
      value |= static_cast<std::uint32_t>(character - 'A' + 10);
    }
  }
  return value;
}

struct HardCase final {
  std::string id;
  bool is_encode;
  std::uint8_t kind;
  std::vector<std::uint32_t> input_words;
  std::vector<std::uint8_t> expected_codes;
  std::uint32_t expected_scale_word;
  std::vector<std::uint32_t> expected_decoded_words;
};

[[nodiscard]] inline std::vector<HardCase> load_hard_cases() {
  const auto bytes = ::kamerton::test::read_bytes(resolve_fixture_path());
  const auto doc = json::parse_protocol_json(bytes);
  const auto &cases_array = json::require_array(
      json::required(json::require_object(doc, "root"), "cases", "root"),
      "cases");
  std::vector<HardCase> result;
  result.reserve(cases_array.size());
  for (const auto &case_val : cases_array) {
    const auto &case_obj = json::require_object(case_val, "case");
    const std::string id(
        json::require_string(json::required(case_obj, "id", "case"), "id"));
    const std::string op(json::require_string(
        json::required(case_obj, "operation", "case"), "operation"));
    const std::string kind_str(
        json::require_string(json::required(case_obj, "kind", "case"), "kind"));
    const bool is_encode = (op == "encode");
    const std::uint8_t kind =
        kind_str == "signed_first_moment" ? std::uint8_t{0U} : std::uint8_t{1U};

    std::vector<std::uint32_t> input_words;
    if (is_encode) {
      const auto &in_arr = json::require_array(
          json::required(case_obj, "input_words", "case"), "input_words");
      input_words.reserve(in_arr.size());
      for (const auto &w_val : in_arr) {
        input_words.push_back(
            parse_hex_u32(json::require_string(w_val, "input_word")));
      }
    }

    const auto &codes_arr = json::require_array(
        json::required(case_obj, is_encode ? "expected_codes" : "codes",
                       "case"),
        "codes");
    std::vector<std::uint8_t> expected_codes;
    expected_codes.reserve(codes_arr.size());
    for (const auto &c_val : codes_arr) {
      expected_codes.push_back(static_cast<std::uint8_t>(
          std::get<kamerton::configuration::detail::JsonNumber>(c_val.storage)
              .value));
    }

    const std::string scale_hex(json::require_string(
        json::required(
            case_obj, is_encode ? "expected_scale_word" : "scale_word", "case"),
        "scale"));
    const std::uint32_t expected_scale_word = parse_hex_u32(scale_hex);

    const auto &dec_arr = json::require_array(
        json::required(case_obj, "expected_decoded_words", "case"),
        "expected_decoded_words");
    std::vector<std::uint32_t> expected_decoded_words;
    expected_decoded_words.reserve(dec_arr.size());
    for (const auto &dw_val : dec_arr) {
      expected_decoded_words.push_back(
          parse_hex_u32(json::require_string(dw_val, "decoded_word")));
    }

    result.push_back(HardCase{
        .id = std::move(id),
        .is_encode = is_encode,
        .kind = kind,
        .input_words = std::move(input_words),
        .expected_codes = std::move(expected_codes),
        .expected_scale_word = expected_scale_word,
        .expected_decoded_words = std::move(expected_decoded_words),
    });
  }
  return result;
}

} // namespace kamerton::test::q8_hard_cases
