#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>

namespace kamerton::hip::backend::detail {

/** Parsed Tensile/hipBLASLt macro-tile dimensions (`MT<rows>x<cols>x<depth>`).
 */
struct MacroTileDimensions final {
  std::uint64_t rows = 0U;
  std::uint64_t columns = 0U;
  std::uint64_t depth = 0U;
  bool operator==(const MacroTileDimensions &) const = default;
};

/** Column-major provider problem extents and device compute-unit count used by
 * the deterministic heuristic selector. */
struct HeuristicProblemDimensions final {
  std::uint64_t provider_rows = 0U;
  std::uint64_t provider_columns = 0U;
  std::uint64_t shared_dimension = 0U;
  std::uint64_t compute_unit_count = 1U;
};

/** Metadata exposed by hipBLASLt for one usable heuristic candidate. */
struct HeuristicCandidateMetadata final {
  std::size_t heuristic_rank = 0U;
  std::size_t workspace_bytes = 0U;
  std::int32_t solution_index = -1;
  std::string_view kernel_name;

  [[nodiscard]] constexpr bool
  outranks_tie_break(const HeuristicCandidateMetadata &other) const noexcept {
    if (heuristic_rank != other.heuristic_rank) {
      return heuristic_rank < other.heuristic_rank;
    }
    return solution_index < other.solution_index;
  }

  [[nodiscard]] constexpr bool
  outranks_workspace(const HeuristicCandidateMetadata &other) const noexcept {
    if (workspace_bytes != other.workspace_bytes) {
      return workspace_bytes < other.workspace_bytes;
    }
    return outranks_tie_break(other);
  }
};

namespace heuristic_detail {

[[nodiscard]] constexpr std::optional<std::uint64_t>
parse_positive_decimal(std::string_view text, std::size_t &position) noexcept {
  const std::size_t start = position;
  std::uint64_t value = 0U;
  constexpr std::uint64_t max_value = std::numeric_limits<std::uint64_t>::max();
  while (position < text.size() && text[position] >= '0' &&
         text[position] <= '9') {
    const auto digit = static_cast<std::uint64_t>(text[position] - '0');
    if (value > (max_value - digit) / 10U) {
      return std::nullopt;
    }
    value = (value * 10U) + digit;
    ++position;
  }
  if (position == start || value == 0U) {
    return std::nullopt;
  }
  return value;
}

[[nodiscard]] constexpr std::optional<std::uint64_t>
parse_dimension_with_separator(std::string_view text, std::size_t &position,
                               char separator) noexcept {
  const auto dimension = parse_positive_decimal(text, position);
  if (!dimension.has_value() || position >= text.size() ||
      text[position] != separator) {
    return std::nullopt;
  }
  ++position;
  return dimension;
}

[[nodiscard]] constexpr std::optional<MacroTileDimensions>
parse_macro_tile_at(std::string_view kernel_name,
                    std::size_t token_start) noexcept {
  std::size_t position = token_start + 2U;
  const auto rows = parse_dimension_with_separator(kernel_name, position, 'x');
  if (!rows.has_value()) {
    return std::nullopt;
  }
  const auto columns =
      parse_dimension_with_separator(kernel_name, position, 'x');
  if (!columns.has_value()) {
    return std::nullopt;
  }
  const auto depth = parse_positive_decimal(kernel_name, position);
  const bool valid_end =
      position == kernel_name.size() || kernel_name[position] == '_';
  if (!depth.has_value() || !valid_end) {
    return std::nullopt;
  }
  return MacroTileDimensions{
      .rows = *rows,
      .columns = *columns,
      .depth = *depth,
  };
}

struct DivisionPair final {
  std::uint64_t numerator = 0U;
  std::uint64_t denominator = 1U;
};

[[nodiscard]] constexpr std::uint64_t ceil_divide(DivisionPair pair) noexcept {
  if (pair.numerator == 0U || pair.denominator == 0U) {
    return 0U;
  }
  return ((pair.numerator - 1U) / pair.denominator) + 1U;
}

[[nodiscard]] constexpr std::uint64_t
saturating_multiply(std::uint64_t left, std::uint64_t right) noexcept {
  if (left == 0U || right == 0U) {
    return 0U;
  }
  if (left > std::numeric_limits<std::uint64_t>::max() / right) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return left * right;
}

struct TileScore final {
  std::uint64_t active_compute_units = 0U;
  std::uint64_t useful_area = 0U;
  std::uint64_t tile_perimeter = 1U;
  std::uint64_t useful_depth = 0U;

  [[nodiscard]] constexpr int
  compare_to(const TileScore &other) const noexcept {
    if (active_compute_units != other.active_compute_units) {
      return active_compute_units > other.active_compute_units ? 1 : -1;
    }
    const auto lhs_ai = static_cast<unsigned __int128>(useful_area) *
                        static_cast<unsigned __int128>(other.tile_perimeter);
    const auto rhs_ai = static_cast<unsigned __int128>(other.useful_area) *
                        static_cast<unsigned __int128>(tile_perimeter);
    if (lhs_ai != rhs_ai) {
      return lhs_ai > rhs_ai ? 1 : -1;
    }
    if (useful_depth != other.useful_depth) {
      return useful_depth > other.useful_depth ? 1 : -1;
    }
    return 0;
  }
};

[[nodiscard]] constexpr TileScore
score_macro_tile(const MacroTileDimensions &tile,
                 const HeuristicProblemDimensions &problem) noexcept {
  const std::uint64_t row_tiles = ceil_divide(
      {.numerator = problem.provider_rows, .denominator = tile.rows});
  const std::uint64_t column_tiles = ceil_divide(
      {.numerator = problem.provider_columns, .denominator = tile.columns});
  const std::uint64_t total_tiles =
      saturating_multiply(row_tiles, column_tiles);
  const std::uint64_t cu_budget =
      std::max<std::uint64_t>(problem.compute_unit_count, 1U);
  const std::uint64_t useful_rows = std::min(problem.provider_rows, tile.rows);
  const std::uint64_t useful_columns =
      std::min(problem.provider_columns, tile.columns);
  return {
      .active_compute_units = std::min(total_tiles, cu_budget),
      .useful_area = saturating_multiply(useful_rows, useful_columns),
      .tile_perimeter = tile.rows + tile.columns,
      .useful_depth = std::min(problem.shared_dimension, tile.depth),
  };
}

[[nodiscard]] constexpr std::size_t select_first_heuristic(
    std::span<const HeuristicCandidateMetadata> candidates) noexcept {
  std::size_t first = 0U;
  for (std::size_t index = 1U; index < candidates.size(); ++index) {
    if (candidates[index].outranks_tie_break(candidates[first])) {
      first = index;
    }
  }
  return first;
}

[[nodiscard]] constexpr std::size_t select_workspace_baseline(
    std::span<const HeuristicCandidateMetadata> candidates) noexcept {
  std::size_t baseline = 0U;
  for (std::size_t index = 1U; index < candidates.size(); ++index) {
    if (candidates[index].outranks_workspace(candidates[baseline])) {
      baseline = index;
    }
  }
  return baseline;
}

} // namespace heuristic_detail

/** Extract the `MT<rows>x<cols>x<depth>` macro-tile token from a hipBLASLt
 * kernel name, or `std::nullopt` when the metadata is absent or unrecognized.
 */
[[nodiscard]] constexpr std::optional<MacroTileDimensions>
parse_macro_tile(std::string_view kernel_name) noexcept {
  std::size_t search_from = 0U;
  while (search_from < kernel_name.size()) {
    const std::size_t found = kernel_name.find("MT", search_from);
    if (found == std::string_view::npos) {
      return std::nullopt;
    }
    const bool at_token_boundary =
        found == 0U || kernel_name[found - 1U] == '_';
    if (at_token_boundary) {
      if (const auto parsed =
              heuristic_detail::parse_macro_tile_at(kernel_name, found);
          parsed.has_value()) {
        return parsed;
      }
    }
    search_from = found + 2U;
  }
  return std::nullopt;
}

/** Deterministically select one usable hipBLASLt heuristic candidate using
 * zero-workspace preference and parsed macro-tile geometry. Whenever vendor
 * tile metadata is unknown on the first heuristic candidate or minimum-
 * workspace baseline, fall back directly to the first heuristic candidate
 * without letting workspace ranking bypass it. */
[[nodiscard]] constexpr std::size_t select_heuristic_candidate_index(
    std::span<const HeuristicCandidateMetadata> candidates,
    const HeuristicProblemDimensions &problem) noexcept {
  if (candidates.empty()) {
    return 0U;
  }
  const std::size_t first_heuristic =
      heuristic_detail::select_first_heuristic(candidates);
  if (!parse_macro_tile(candidates[first_heuristic].kernel_name).has_value()) {
    return first_heuristic;
  }
  const std::size_t baseline =
      heuristic_detail::select_workspace_baseline(candidates);
  const auto baseline_tile = parse_macro_tile(candidates[baseline].kernel_name);
  if (!baseline_tile.has_value()) {
    return first_heuristic;
  }
  std::size_t chosen = baseline;
  auto chosen_score =
      heuristic_detail::score_macro_tile(*baseline_tile, problem);
  const std::size_t required_workspace = candidates[baseline].workspace_bytes;
  for (std::size_t index = 0U; index < candidates.size(); ++index) {
    if (candidates[index].workspace_bytes != required_workspace) {
      continue;
    }
    const auto tile = parse_macro_tile(candidates[index].kernel_name);
    if (!tile.has_value()) {
      continue;
    }
    const auto score = heuristic_detail::score_macro_tile(*tile, problem);
    const int comparison = score.compare_to(chosen_score);
    if (comparison > 0 ||
        (comparison == 0 &&
         candidates[index].outranks_tie_break(candidates[chosen]))) {
      chosen = index;
      chosen_score = score;
    }
  }
  return chosen;
}

} // namespace kamerton::hip::backend::detail
