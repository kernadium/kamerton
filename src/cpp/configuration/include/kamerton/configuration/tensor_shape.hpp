#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace kamerton::configuration {

/** Immutable rank-zero through rank-eight shape with checked element count. */
class TensorShape final {
public:
  static constexpr std::size_t maximum_rank = 8U;

  explicit TensorShape(std::span<const std::uint64_t> dimensions);

  template <std::size_t Rank>
  explicit TensorShape(const std::array<std::uint64_t, Rank> &dimensions)
      : TensorShape(std::span<const std::uint64_t>(dimensions)) {}

  [[nodiscard]] std::uint8_t rank() const noexcept { return rank_; }
  [[nodiscard]] std::span<const std::uint64_t> dimensions() const noexcept {
    return std::span{dimensions_}.first(rank_);
  }
  [[nodiscard]] std::uint64_t checked_element_count() const noexcept {
    return checked_element_count_;
  }
  [[nodiscard]] std::uint64_t dimension(std::size_t axis) const;

  friend bool operator==(const TensorShape &, const TensorShape &) = default;

private:
  std::array<std::uint64_t, maximum_rank> dimensions_{};
  std::uint64_t checked_element_count_ = 1U;
  std::uint8_t rank_ = 0U;
};

} // namespace kamerton::configuration
