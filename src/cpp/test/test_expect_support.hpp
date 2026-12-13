#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kamerton::test {

namespace detail {

template <typename Fn>
[[nodiscard]] inline bool try_catch_expected(Fn && /*execute*/) {
  return false;
}

template <typename Exception, typename... Rest, typename Fn>
[[nodiscard]] inline bool try_catch_expected(Fn &&execute) {
  try {
    static_cast<void>(std::forward<Fn>(execute)());
    return false;
  } catch (const Exception &) {
    return true;
  } catch (...) {
    if constexpr (sizeof...(Rest) > 0U) {
      return try_catch_expected<Rest...>([]() { throw; });
    }
    throw;
  }
}

} // namespace detail

inline void expect(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

template <typename Exception, typename... Rest, typename Fn>
inline void expect_throws(Fn &&execute, std::string_view message) {
  const bool caught =
      detail::try_catch_expected<Exception, Rest...>(std::forward<Fn>(execute));
  expect(caught, message);
}

template <typename Exception, typename Fn>
inline void expect_throws_message(Fn &&execute, std::string_view expected,
                                  std::string_view message) {
  try {
    static_cast<void>(std::forward<Fn>(execute)());
  } catch (const Exception &error) {
    expect(error.what() == expected, message);
    return;
  }
  throw std::runtime_error(std::string(message));
}

template <typename Operation>
inline void execute_data_driven_case(std::string_view case_id,
                                     Operation &&operation) {
  try {
    static_cast<void>(std::forward<Operation>(operation)());
  } catch (const std::exception &error) {
    throw std::runtime_error(std::string(case_id) + ": " + error.what());
  }
}

[[nodiscard]] inline std::vector<std::byte> bytes_of(std::string_view text) {
  std::vector<std::byte> result;
  result.reserve(text.size());
  for (const char ch : text) {
    result.push_back(static_cast<std::byte>(static_cast<unsigned char>(ch)));
  }
  return result;
}

[[nodiscard]] inline std::string text_of(std::span<const std::byte> source) {
  std::string result;
  result.reserve(source.size());
  for (const std::byte byte : source) {
    result.push_back(static_cast<char>(std::to_integer<unsigned char>(byte)));
  }
  return result;
}

[[nodiscard]] inline std::vector<std::byte> binary32_payload(float value) {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  std::vector<std::byte> result(sizeof(std::uint32_t));
  for (std::byte &octet : result) {
    octet = static_cast<std::byte>(bits & 0xffU);
    bits >>= 8U;
  }
  return result;
}

template <typename Error, typename Operation, typename ErrorCode>
inline void expect_error_code(Operation &&operation, ErrorCode expected,
                              std::string_view wrong_code_message,
                              std::string_view missing_error_message) {
  try {
    std::forward<Operation>(operation)();
  } catch (const Error &error) {
    if (error.code() == expected) {
      return;
    }
    throw std::runtime_error(std::string(wrong_code_message));
  }
  throw std::runtime_error(std::string(missing_error_message));
}

template <typename ErrorCode, typename ErrorType, typename IdentifierFn>
inline void
verify_closed_runner_error_identities(IdentifierFn &&resolve_identifier) {
  struct Identity final {
    ErrorCode code;
    std::string_view word;
  };
  const std::array identities{
      Identity{ErrorCode::invalid_json_format, "invalid_json_format"},
      Identity{ErrorCode::invalid_request_schema, "invalid_request_schema"},
      Identity{ErrorCode::unsupported_protocol, "unsupported_protocol"},
      Identity{ErrorCode::noncanonical_request_id, "noncanonical_request_id"},
      Identity{ErrorCode::unsupported_verb, "unsupported_verb"},
      Identity{ErrorCode::invalid_execution, "invalid_execution"},
      Identity{ErrorCode::invalid_artifact, "invalid_artifact"},
      Identity{ErrorCode::substitution_not_allowed, "substitution_not_allowed"},
      Identity{ErrorCode::invalid_operation_shape, "invalid_operation_shape"},
      Identity{ErrorCode::batch_admission_failed, "batch_admission_failed"},
      Identity{ErrorCode::output_set_mismatch, "output_set_mismatch"},
      Identity{ErrorCode::output_commit_failed, "output_commit_failed"},
  };
  for (const auto &identity : identities) {
    if (resolve_identifier(identity.code) != identity.word) {
      throw std::runtime_error("runner error identifier mismatch for " +
                               std::string(identity.word));
    }
  }
  bool caught = false;
  try {
    static_cast<void>(resolve_identifier(static_cast<ErrorCode>(255U)));
  } catch (const ErrorType &error) {
    caught = true;
    expect(error.code() == ErrorCode::invalid_request_schema,
           "unexpected error code for out-of-registry runner error");
    expect(std::string_view(error.what()) ==
               "runner error code is outside the closed registry",
           "unexpected message for out-of-registry runner error");
  }
  expect(caught, "missing exception for out-of-registry runner error");
}

} // namespace kamerton::test
