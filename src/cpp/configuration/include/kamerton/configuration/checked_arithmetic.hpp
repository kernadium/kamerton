#pragma once

#include <concepts>
#include <cstdint>
#include <limits>
#include <string_view>

namespace kamerton::configuration {
namespace detail {

[[noreturn]] void throw_u64_overflow(std::string_view overflow_message);

[[nodiscard]] constexpr bool u64_add_overflows(std::uint64_t left,
                                               std::uint64_t right) noexcept {
  return left > std::numeric_limits<std::uint64_t>::max() - right;
}

[[nodiscard]] constexpr bool
u64_multiply_overflows(std::uint64_t left, std::uint64_t right) noexcept {
  return right != 0U &&
         left > std::numeric_limits<std::uint64_t>::max() / right;
}

} // namespace detail

template <std::invocable ErrorFactory>
[[nodiscard]] std::uint64_t checked_add_u64(std::uint64_t left,
                                            std::uint64_t right,
                                            const ErrorFactory &error_factory) {
  if (detail::u64_add_overflows(left, right)) {
    throw error_factory();
  }
  return left + right;
}

[[nodiscard]] inline std::uint64_t
checked_add_u64(std::uint64_t left, std::uint64_t right,
                std::string_view overflow_message) {
  if (detail::u64_add_overflows(left, right)) {
    detail::throw_u64_overflow(overflow_message);
  }
  return left + right;
}

template <std::invocable ErrorFactory>
[[nodiscard]] std::uint64_t
checked_multiply_u64(std::uint64_t left, std::uint64_t right,
                     const ErrorFactory &error_factory) {
  if (detail::u64_multiply_overflows(left, right)) {
    throw error_factory();
  }
  return left * right;
}

[[nodiscard]] inline std::uint64_t
checked_multiply_u64(std::uint64_t left, std::uint64_t right,
                     std::string_view overflow_message) {
  if (detail::u64_multiply_overflows(left, right)) {
    detail::throw_u64_overflow(overflow_message);
  }
  return left * right;
}

} // namespace kamerton::configuration
