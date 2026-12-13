#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <string_view>
#include <utility>

#include "../../../source/backend/matrix_multiplication/hipblaslt_heuristic_selection.hpp"
#include "../../../source/backend/matrix_multiplication/hipblaslt_problem_key.hpp"

namespace detail = kamerton::hip::backend::detail;

namespace {

[[nodiscard]] detail::HipBlasLtMatrixProduct example_product() {
  return {.left = {.values = nullptr,
                   .operation = detail::ProviderOperation::none,
                   .stored_rows = 2U,
                   .stored_columns = 3U,
                   .leading_dimension = 2},
          .right = {.values = nullptr,
                    .operation = detail::ProviderOperation::transpose,
                    .stored_rows = 3U,
                    .stored_columns = 4U,
                    .leading_dimension = 3},
          .output_rows = 3U,
          .output_columns = 4U,
          .shared_dimension = 2U,
          .result = nullptr,
          .result_type = detail::ProviderResultType::bf16,
          .bias = nullptr};
}

TEST_CASE("Should reuse a descriptor identity when only product data addresses "
          "change") {
  // Given: one descriptor problem with independently supplied data addresses.
  const auto original = example_product();
  auto changed = original;
  const std::uint16_t operand = 0U;
  std::uint16_t output = 0U;
  // When: the operands and result refer to new storage with unchanged layouts.
  changed.left.values = &operand;
  changed.right.values = &operand;
  changed.result = &output;
  // Then: data addresses do not mint another provider descriptor/algorithm.
  CHECK(detail::matrix_problem_key(changed) ==
        detail::matrix_problem_key(original));
}

TEST_CASE("Should require another descriptor identity when a problem binding "
          "changes") {
  // Given: the exact shape, physical layout, operation, store and bias binding.
  const auto original = example_product();
  const std::uint16_t bias = 0U;
  using Mutation = void (*)(detail::HipBlasLtMatrixProduct &);
  const std::array<std::pair<std::string_view, Mutation>, 12U> mutations{{
      {"left-operation",
       +[](detail::HipBlasLtMatrixProduct &product) {
         product.left.operation = detail::ProviderOperation::transpose;
       }},
      {"left-rows",
       +[](detail::HipBlasLtMatrixProduct &product) {
         ++product.left.stored_rows;
       }},
      {"left-columns",
       +[](detail::HipBlasLtMatrixProduct &product) {
         ++product.left.stored_columns;
       }},
      {"left-stride",
       +[](detail::HipBlasLtMatrixProduct &product) {
         ++product.left.leading_dimension;
       }},
      {"right-operation",
       +[](detail::HipBlasLtMatrixProduct &product) {
         product.right.operation = detail::ProviderOperation::none;
       }},
      {"right-rows",
       +[](detail::HipBlasLtMatrixProduct &product) {
         ++product.right.stored_rows;
       }},
      {"right-columns",
       +[](detail::HipBlasLtMatrixProduct &product) {
         ++product.right.stored_columns;
       }},
      {"right-stride",
       +[](detail::HipBlasLtMatrixProduct &product) {
         ++product.right.leading_dimension;
       }},
      {"output-rows",
       +[](detail::HipBlasLtMatrixProduct &product) { ++product.output_rows; }},
      {"output-columns",
       +[](detail::HipBlasLtMatrixProduct &product) {
         ++product.output_columns;
       }},
      {"shared-dimension",
       +[](detail::HipBlasLtMatrixProduct &product) {
         ++product.shared_dimension;
       }},
      {"result-format",
       +[](detail::HipBlasLtMatrixProduct &product) {
         product.result_type = detail::ProviderResultType::fp32;
       }},
  }};
  // When: each independent provider descriptor field changes.
  // Then: none can accidentally reuse the original prepared problem.
  for (const auto &[case_id, mutation] : mutations) {
    CAPTURE(case_id);
    auto changed = original;
    mutation(changed);
    CHECK_FALSE(detail::matrix_problem_key(changed) ==
                detail::matrix_problem_key(original));
  }
  auto changed = original;
  changed.bias = &bias;
  CHECK_FALSE(detail::matrix_problem_key(changed) ==
              detail::matrix_problem_key(original));
}

TEST_CASE("Should reuse the existing scalar normalization when operations "
          "differ") {
  // Given: the existing all-scalar operation-equivalence contract.
  auto original = example_product();
  original.left.stored_rows = original.left.stored_columns = 1U;
  original.right.stored_rows = original.right.stored_columns = 1U;
  original.left.leading_dimension = original.right.leading_dimension = 1;
  original.output_rows = original.output_columns = original.shared_dimension =
      1U;
  auto changed = original;
  // When: only the identity scalar transposes differ.
  changed.left.operation = detail::ProviderOperation::transpose;
  changed.right.operation = detail::ProviderOperation::none;
  // Then: the cache uses the same normalization as actual execution.
  CHECK(detail::matrix_problem_key(changed) ==
        detail::matrix_problem_key(original));
}

TEST_CASE("Should parse Tensile macro-tile metadata and reject malformed names "
          "when inspecting heuristic candidates") {
  // Given: representative kernel names with valid, missing and malformed
  // tokens.
  const std::string_view valid_name =
      "Cijk_Ailk_Bjlk_BSS_UserArgs_MT64x96x32_MI16x16x1";
  const std::string_view leading_name = "MT128x48x32";

  // When: each candidate name is parsed for macro-tile dimensions.
  const auto valid = detail::parse_macro_tile(valid_name);
  const auto leading = detail::parse_macro_tile(leading_name);
  const auto non_boundary =
      detail::parse_macro_tile("prefix_XMT64x96x32_suffix");
  const auto zero_extent = detail::parse_macro_tile("prefix_MT0x96x32_suffix");
  const auto extra_dimension =
      detail::parse_macro_tile("prefix_MT64x96x32x4_suffix");
  const auto unknown_name =
      detail::parse_macro_tile("opaque_vendor_kernel_name");

  // Then: valid tokens return exact dimensions and malformed or unknown names
  // yield nullopt.
  REQUIRE(valid.has_value());
  CHECK(valid.value() ==
        detail::MacroTileDimensions{.rows = 64U, .columns = 96U, .depth = 32U});
  REQUIRE(leading.has_value());
  CHECK(leading.value() == detail::MacroTileDimensions{
                               .rows = 128U, .columns = 48U, .depth = 32U});
  CHECK_FALSE(non_boundary.has_value());
  CHECK_FALSE(zero_extent.has_value());
  CHECK_FALSE(extra_dimension.has_value());
  CHECK_FALSE(unknown_name.has_value());
}

TEST_CASE(
    "Should select zero-workspace high-intensity macro-tile and fall back "
    "to heuristic rank zero when metadata is unknown") {
  // Given: saturating, narrow, unknown-metadata, and tied candidate tables.
  const detail::HeuristicProblemDimensions large_problem{
      .provider_rows = 2048U,
      .provider_columns = 768U,
      .shared_dimension = 16384U,
      .compute_unit_count = 40U,
  };
  const std::array<detail::HeuristicCandidateMetadata, 4U> candidates{{
      {.heuristic_rank = 0U,
       .workspace_bytes = 0U,
       .solution_index = 100,
       .kernel_name = "Cijk_MT32x32x64_TLDS0"},
      {.heuristic_rank = 1U,
       .workspace_bytes = 4096U,
       .solution_index = 101,
       .kernel_name = "Cijk_MT128x128x32_TLDS0"},
      {.heuristic_rank = 2U,
       .workspace_bytes = 0U,
       .solution_index = 102,
       .kernel_name = "Cijk_MT64x96x32_TLDS0"},
      {.heuristic_rank = 3U,
       .workspace_bytes = 0U,
       .solution_index = 103,
       .kernel_name = "Cijk_MT128x48x32_TLDS0"},
  }};
  const detail::HeuristicProblemDimensions narrow_problem{
      .provider_rows = 1U,
      .provider_columns = 16384U,
      .shared_dimension = 768U,
      .compute_unit_count = 40U,
  };
  const std::array<detail::HeuristicCandidateMetadata, 2U> narrow_candidates{{
      {.heuristic_rank = 0U,
       .workspace_bytes = 0U,
       .solution_index = 10,
       .kernel_name = "Cijk_MT128x128x32_TLDS0"},
      {.heuristic_rank = 1U,
       .workspace_bytes = 0U,
       .solution_index = 11,
       .kernel_name = "Cijk_MT16x64x32_TLDS0"},
  }};
  const std::array<detail::HeuristicCandidateMetadata, 2U> unknown_candidates{{
      {.heuristic_rank = 0U,
       .workspace_bytes = 0U,
       .solution_index = 20,
       .kernel_name = "unknown_kernel_format"},
      {.heuristic_rank = 1U,
       .workspace_bytes = 0U,
       .solution_index = 21,
       .kernel_name = "Cijk_MT64x96x32_TLDS0"},
  }};
  constexpr std::array<detail::HeuristicCandidateMetadata, 2U>
      mixed_workspace_unknown{{
          {.heuristic_rank = 0U,
           .workspace_bytes = 1024U,
           .solution_index = 20,
           .kernel_name = "unknown_kernel_format"},
          {.heuristic_rank = 1U,
           .workspace_bytes = 0U,
           .solution_index = 21,
           .kernel_name = "Cijk_MT8x8x8_TLDS0"},
      }};
  constexpr std::array<detail::HeuristicCandidateMetadata, 2U>
      mixed_workspace_unknown_baseline{{
          {.heuristic_rank = 0U,
           .workspace_bytes = 1024U,
           .solution_index = 22,
           .kernel_name = "Cijk_MT64x64x32_TLDS0"},
          {.heuristic_rank = 1U,
           .workspace_bytes = 0U,
           .solution_index = 23,
           .kernel_name = "unknown_kernel_format"},
      }};
  static_assert(detail::select_heuristic_candidate_index(
                    mixed_workspace_unknown, {.provider_rows = 2048U,
                                              .provider_columns = 768U,
                                              .shared_dimension = 16384U,
                                              .compute_unit_count = 40U}) ==
                0U);
  static_assert(
      detail::select_heuristic_candidate_index(
          mixed_workspace_unknown_baseline, {.provider_rows = 2048U,
                                             .provider_columns = 768U,
                                             .shared_dimension = 16384U,
                                             .compute_unit_count = 40U}) == 0U);
  const std::array<detail::HeuristicCandidateMetadata, 2U> tied_candidates{{
      {.heuristic_rank = 2U,
       .workspace_bytes = 0U,
       .solution_index = 50,
       .kernel_name = "Cijk_MT64x96x32_A"},
      {.heuristic_rank = 1U,
       .workspace_bytes = 0U,
       .solution_index = 90,
       .kernel_name = "Cijk_MT64x96x32_B"},
  }};

  // When: deterministic zero-workspace selection evaluates each problem.
  const std::size_t large_pick =
      detail::select_heuristic_candidate_index(candidates, large_problem);
  const std::size_t narrow_pick = detail::select_heuristic_candidate_index(
      narrow_candidates, narrow_problem);
  const std::size_t unknown_pick = detail::select_heuristic_candidate_index(
      unknown_candidates, large_problem);
  const std::size_t mixed_unknown_pick =
      detail::select_heuristic_candidate_index(mixed_workspace_unknown,
                                               large_problem);
  const std::size_t mixed_unknown_baseline_pick =
      detail::select_heuristic_candidate_index(mixed_workspace_unknown_baseline,
                                               large_problem);
  const std::size_t tied_pick =
      detail::select_heuristic_candidate_index(tied_candidates, large_problem);

  // Then: zero-workspace MT64x96 wins on the large problem, narrow lanes beat
  // oversized tiles, unknown metadata falls back to rank 0 even across mixed
  // workspaces, and ties break on lower heuristic rank.
  CHECK(large_pick == 2U);
  CHECK(narrow_pick == 1U);
  CHECK(unknown_pick == 0U);
  CHECK(mixed_unknown_pick == 0U);
  CHECK(mixed_unknown_baseline_pick == 0U);
  CHECK(tied_pick == 1U);
}

} // namespace
