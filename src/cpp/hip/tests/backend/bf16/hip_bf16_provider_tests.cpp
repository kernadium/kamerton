// source-exception: rules=SOURCE_MODULE_SIZE; reason=One matrix; owner=HIP
// One provider-contract matrix joins exact BF16 words, orientation and layout
// controls, complete candidate search, and nonfinite refusals. Splitting this
// fixture would duplicate its shared setup or separate coupled authority and
// exact-store assertions.
#include <iostream>

#include <hipblaslt/hipblaslt.h>

#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../../../source/backend/hip_device/hip_device_resources.hpp"
#include "../../../source/backend/matrix_multiplication/hipblaslt_matrix_route.hpp"
#include "../../../source/backend/matrix_multiplication/hipblaslt_problem_key.hpp"
#include "../hip_device_test_support.hpp"
#include "hip_bf16_test_support.hpp"
#include "kamerton/hip/kernels/kernel_contract.hpp"

namespace backend = kamerton::hip::backend;
namespace configuration = kamerton::configuration;
namespace kernels = kamerton::hip::kernels;
namespace support = kamerton::hip::backend::test_support;
namespace bf16 = kamerton::hip::backend::test_support::bf16;

namespace {

constexpr std::uint64_t output_rows = 19U;
constexpr std::uint64_t shared_dimension = 37U;
constexpr std::uint64_t output_columns = 23U;

backend::detail::HipBlasLtMatrixProduct
no_method_product(const std::uint16_t *left, const std::uint16_t *right,
                  void *result) {
  using namespace backend::detail;
  return {
      .left = {left, ProviderOperation::transpose, 3U, 2U, 3},
      .right = {right, ProviderOperation::none, 2U, 2U, 2},
      .output_rows = 3U,
      .output_columns = 2U,
      .shared_dimension = 2U,
      .result = result,
      .result_type = ProviderResultType::fp32,
  };
}

struct MatrixExtent final {
  std::uint64_t rows;
  std::uint64_t columns;
};

/** Deterministic operand codes drawn from `alphabet` by position. */
[[nodiscard]] std::vector<std::uint16_t>
alphabet_codes(MatrixExtent extent, std::span<const std::uint16_t> alphabet,
               std::uint64_t salt) {
  std::vector<std::uint16_t> codes;
  codes.reserve(extent.rows * extent.columns);
  for (std::uint64_t row = 0U; row < extent.rows; ++row) {
    for (std::uint64_t column = 0U; column < extent.columns; ++column) {
      const std::uint64_t position =
          (row * 5U) + (column * 3U) + (row * column) + salt;
      codes.push_back(alphabet[position % alphabet.size()]);
    }
  }
  return codes;
}

[[nodiscard]] std::vector<float>
exact_product(std::span<const std::uint16_t> left_codes,
              std::span<const std::uint16_t> right_codes) {
  std::vector<float> exact;
  exact.reserve(output_rows * output_columns);
  for (std::uint64_t row = 0U; row < output_rows; ++row) {
    for (std::uint64_t column = 0U; column < output_columns; ++column) {
      double sum = 0.0;
      for (std::uint64_t shared = 0U; shared < shared_dimension; ++shared) {
        sum +=
            static_cast<double>(std::bit_cast<float>(
                std::uint32_t{left_codes[(row * shared_dimension) + shared]}
                << 16U)) *
            static_cast<double>(std::bit_cast<float>(
                std::uint32_t{right_codes[(shared * output_columns) + column]}
                << 16U));
      }
      exact.push_back(static_cast<float>(sum));
    }
  }
  return exact;
}

[[nodiscard]] std::vector<std::uint16_t>
exact_bf16_codes(std::span<const float> exact) {
  std::vector<std::uint16_t> codes;
  codes.reserve(exact.size());
  for (const float value : exact) {
    codes.push_back(
        static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16U));
  }
  return codes;
}

[[nodiscard]] bool
provider_route_is_declared(const backend::DeviceRouteEvidence &route,
                           std::string_view numeric_route) {
  return route.provider_id == "hipblaslt" &&
         route.numeric_route == numeric_route &&
         route.reduction_route == "provider_selected_matrix_route" &&
         route.contraction_policy == "provider_selected_matrix_route" &&
         route.layout_materialization_count == 0U;
}

constexpr std::array direct_layouts{
    bf16::MatrixLayout::row_major, bf16::MatrixLayout::column_major,
    bf16::MatrixLayout::padded_offset_row_major,
    bf16::MatrixLayout::padded_offset_column_major};

enum class ProductStore : std::uint8_t { bf16_store, fp32_store };

/** Places deterministic operands from `alphabet` in every direct layout pair,
 * runs the requested provider product twice, and returns failed pair IDs. */
[[nodiscard]] std::vector<std::string>
failing_layout_pairs(std::span<const std::uint16_t> alphabet,
                     ProductStore store) {
  const auto left_codes = alphabet_codes(
      {.rows = output_rows, .columns = shared_dimension}, alphabet, 0U);
  const auto right_codes = alphabet_codes(
      {.rows = shared_dimension, .columns = output_columns}, alphabet, 1U);
  const auto exact = exact_product(left_codes, right_codes);
  const auto expected_codes = exact_bf16_codes(exact);
  auto &executor = support::device_executor();
  const auto execution = bf16::provider_execution();
  std::vector<std::string> failures;
  for (const auto left_layout : direct_layouts) {
    for (const auto right_layout : direct_layouts) {
      const bf16::MatrixStorage left(left_codes, output_rows, shared_dimension,
                                     left_layout);
      const bf16::MatrixStorage right(right_codes, shared_dimension,
                                      output_columns, right_layout);
      bool pair_passed = false;
      if (store == ProductStore::bf16_store) {
        const auto first = executor.matrix_multiplication(
            left.view(), right.view(), execution);
        const auto second = executor.matrix_multiplication(
            left.view(), right.view(), execution);
        pair_passed =
            bf16::codes_of(first.result.values()) == expected_codes &&
            bf16::codes_of(second.result.values()) == expected_codes &&
            provider_route_is_declared(
                first.route,
                "hipblaslt_bf16_matrix_multiplication_fp32_compute_bf16_"
                "store") &&
            !first.provider_solution.kernel_name.empty() &&
            first.provider_solution.solution_index >= 0;
      } else {
        const auto first = executor.matrix_weight_gradient(
            left.view(), right.view(), execution);
        const auto second = executor.matrix_weight_gradient(
            left.view(), right.view(), execution);
        pair_passed =
            std::ranges::equal(first.result.values(), exact) &&
            std::ranges::equal(second.result.values(), exact) &&
            provider_route_is_declared(
                first.route,
                "hipblaslt_bf16_matrix_weight_gradient_fp32_compute_fp32_"
                "store");
      }
      if (!pair_passed) {
        failures.push_back(std::to_string(static_cast<int>(left_layout)) + "x" +
                           std::to_string(static_cast<int>(right_layout)));
      }
    }
  }
  return failures;
}

TEST_CASE("Should reproduce bf16-exact products when hipBLASLt reads every "
          "direct layout") {
  // Given: operands of +-1 over an odd shared dimension, so every exact result
  // is a nonzero odd integer of magnitude at most 37: exactly representable in
  // bf16 and at least half a bf16 ulp (2^-9 relative) from any rounding
  // boundary, far beyond the provider's measured binary32 accumulation
  // variation (measured_for_named_target hipBLASLt 1.4.1 on gfx1151), with NaN
  // codes in every nonlogical padding slot.
  constexpr std::array<std::uint16_t, 2U> signs{0x3F80, 0xBF80};

  // When: every direct layout pair runs twice on the provider route.
  const auto failures = failing_layout_pairs(signs, ProductStore::bf16_store);

  // Then: all sixteen pairs published the exact codes with evidence.
  CHECK(failures.empty());
}

TEST_CASE("Should reproduce exact fp32 stores when hipBLASLt sums positive "
          "integers") {
  // Given: operands of 1 and 2 over an odd shared dimension, so every exact
  // result is an integer in [37, 148], exact in binary32 under any summation
  // order; the provider's measured binary32 variation appears only with
  // negative partial sums, so these sums are exact on the pinned target
  // (measured_for_named_target hipBLASLt 1.4.1 on gfx1151).
  constexpr std::array<std::uint16_t, 2U> positives{0x3F80, 0x4000};

  // When: every direct layout pair runs twice on the fp32-store provider route.
  const auto failures =
      failing_layout_pairs(positives, ProductStore::fp32_store);

  // Then: all sixteen pairs published the exact fp32 values.
  CHECK(failures.empty());
}

struct IdentityCase final {
  std::string_view case_id;
  configuration::ExecutionConfiguration execution;
};

/** An execution identity with an explicit dtype triple. */
[[nodiscard]] configuration::ExecutionConfiguration
execution_identity(configuration::ExecutionDataTypes data_types) {
  return {
      configuration::ExecutionTarget{
          .engine_id = "cpp_hip",
          .backend_id = "rocm_hip",
          .provider_id = "hipblaslt",
          .configuration_id = "cpp_hip_rocm_gfx1151_mixed",
          .target_id = "gpu",
          .device_id = "gfx1151",
      },
      data_types,
      "forbid",
  };
}

[[nodiscard]] std::vector<IdentityCase> unsupported_identities() {
  using configuration::NumericDataType;
  std::vector<IdentityCase> cases;
  cases.push_back(
      {.case_id = "fp32_compute_with_bf16_storage",
       .execution = execution_identity({.master = NumericDataType::fp32,
                                        .compute = NumericDataType::fp32,
                                        .accumulation = NumericDataType::fp32,
                                        .storage = NumericDataType::bf16})});
  cases.push_back(
      {.case_id = "bf16_compute_with_fp32_storage",
       .execution = execution_identity({.master = NumericDataType::fp32,
                                        .compute = NumericDataType::bf16,
                                        .accumulation = NumericDataType::fp32,
                                        .storage = NumericDataType::fp32})});
  cases.push_back(
      {.case_id = "binary64_accumulation",
       .execution = execution_identity({.master = NumericDataType::fp32,
                                        .compute = NumericDataType::bf16,
                                        .accumulation = NumericDataType::fp64,
                                        .storage = NumericDataType::bf16})});
  cases.push_back({.case_id = "fp32_dtype_on_bf16_operands",
                   .execution = support::device_execution("hipblaslt")});
  cases.push_back(
      {.case_id = "unknown_provider_a",
       .execution = support::device_execution(
           "unknown_provider_a", configuration::NumericDataType::bf16)});
  cases.push_back(
      {.case_id = "unknown_provider_b",
       .execution = support::device_execution(
           "unknown_provider_b", configuration::NumericDataType::bf16)});
  cases.push_back({.case_id = "other_device",
                   .execution = support::device_execution(
                       "hipblaslt", configuration::NumericDataType::bf16, "gpu",
                       "gfx90a")});
  cases.push_back({.case_id = "materialization_allowed",
                   .execution = support::device_execution(
                       "hipblaslt", configuration::NumericDataType::bf16, "gpu",
                       "gfx1151", "allow")});
  return cases;
}

struct RefusalOperands final {
  bf16::MatrixStorage left;
  bf16::MatrixStorage right;
};

[[nodiscard]] RefusalOperands
positive_refusal_operands(bf16::MatrixLayout right_layout) {
  constexpr std::array<std::uint16_t, 2U> positives{0x3F80, 0x4000};
  bf16::MatrixStorage left(
      alphabet_codes({.rows = 2U, .columns = 3U}, positives, 0U), 2U, 3U,
      bf16::MatrixLayout::row_major);
  bf16::MatrixStorage right(
      alphabet_codes({.rows = 3U, .columns = 2U}, positives, 1U), 3U, 2U,
      right_layout);
  return {.left = std::move(left), .right = std::move(right)};
}

TEST_CASE("Should refuse bf16 device products when the identity is "
          "unsupported") {
  // Given: valid bf16 operands and one unsupported identity per row.
  const auto operands =
      positive_refusal_operands(bf16::MatrixLayout::row_major);
  auto &executor = support::device_executor();
  const auto cases = unsupported_identities();

  // When: each unsupported identity reaches both product store classes.
  for (const auto &identity_case : cases) {
    INFO(identity_case.case_id);
    support::require_backend_error(
        [&] {
          static_cast<void>(executor.matrix_multiplication(
              operands.left.view(), operands.right.view(),
              identity_case.execution));
        },
        backend::DeviceBackendErrorCode::unsupported_execution_configuration);
    support::require_backend_error(
        [&] {
          static_cast<void>(executor.matrix_weight_gradient(
              operands.left.view(), operands.right.view(),
              identity_case.execution));
        },
        backend::DeviceBackendErrorCode::unsupported_execution_configuration);
  }

  // Then: every row reached the same typed no-fallback refusal.
  const std::vector<std::string_view> expected_case_ids{
      "fp32_compute_with_bf16_storage",
      "bf16_compute_with_fp32_storage",
      "binary64_accumulation",
      "fp32_dtype_on_bf16_operands",
      "unknown_provider_a",
      "unknown_provider_b",
      "other_device",
      "materialization_allowed"};
  std::vector<std::string_view> actual_case_ids;
  for (const auto &identity_case : cases) {
    actual_case_ids.push_back(identity_case.case_id);
  }
  CHECK(actual_case_ids == expected_case_ids);
}

TEST_CASE("Should refuse bf16 device products when layout or shape is "
          "unsupported") {
  // Given: a non-unit-stride right operand and a mismatched shared dimension.
  const auto operands =
      positive_refusal_operands(bf16::MatrixLayout::strided_both_axes);
  constexpr std::array<std::uint16_t, 2U> positives{0x3F80, 0x4000};
  const bf16::MatrixStorage mismatched(
      alphabet_codes({.rows = 3U, .columns = 2U}, positives, 1U), 2U, 3U,
      bf16::MatrixLayout::row_major);
  auto &executor = support::device_executor();

  // When: the provider route receives the strided operand, and both routes
  // receive the mismatched shared dimension.
  support::require_kernel_error(
      [&] {
        static_cast<void>(executor.matrix_multiplication(
            operands.left.view(), operands.right.view(),
            bf16::provider_execution()));
      },
      kernels::KernelErrorCode::unsupported_view);
  support::require_kernel_error(
      [&] {
        static_cast<void>(executor.matrix_multiplication(
            operands.left.view(), mismatched.view(),
            bf16::provider_execution()));
      },
      kernels::KernelErrorCode::shared_dimension_mismatch);
  // Then: an unknown provider cannot act as a fallback route.
  CHECK_THROWS_AS(
      static_cast<void>(executor.matrix_multiplication(
          operands.left.view(), operands.right.view(),
          support::device_execution("unknown_provider_a",
                                    configuration::NumericDataType::bf16))),
      backend::DeviceBackendError);
}

TEST_CASE("Should refuse a provider product when hipBLASLt reports no "
          "solution") {
  // Given: the 3x2,K2 FP32-store NT direct-column route rejection on
  // hipBLASLt 1.4.1 / gfx1151. Scalar TN has a positive cache control; narrow
  // FP32-store widths below 8 fail closed with a named error.
  constexpr std::array<std::uint16_t, 6U> left_codes{0x3F80, 0x4000, 0x4040,
                                                     0x4080, 0x40A0, 0x40C0};
  constexpr std::array<std::uint16_t, 4U> right_codes{0x40E0, 0x4100, 0x4110,
                                                      0x4120};
  backend::detail::DeviceContext context;
  backend::detail::DeviceBuffer<std::uint16_t> first(right_codes.size()),
      second(left_codes.size());
  backend::detail::DeviceBuffer<float> result(left_codes.size());
  first.upload(right_codes, context.stream());
  // Stored left COL3x2: retain its actual column-major words, not a copy route.
  constexpr std::array<std::uint16_t, 6U> stored_left{0x3F80, 0x4040, 0x40A0,
                                                      0x4000, 0x4080, 0x40C0};
  second.upload(stored_left, context.stream());
  const backend::detail::HipBlasLtHandle handle;
  // When: only the direct column-major hipBLASLt query receives this NT
  // request.

  const auto product =
      no_method_product(second.data(), first.data(), result.data());
  // Then: both the initial search and its retained no-method result preserve
  // the typed refusal and name the width-below-8 limit and product shape.
  for (const auto round : {0U, 1U}) {
    CAPTURE(round);
    try {
      static_cast<void>(backend::detail::execute_hipblaslt_matrix_product(
          handle, product, context.stream()));
      FAIL("unsupported narrow hipBLASLt product unexpectedly succeeded");
    } catch (const backend::DeviceBackendError &error) {
      CHECK(error.code() ==
            backend::DeviceBackendErrorCode::provider_problem_unsupported);
      const std::string_view message(error.what());
      CHECK(message.find("below 8") != std::string_view::npos);
      CHECK(message.find("3x2 * 2x2 -> FP32") != std::string_view::npos);
    }
    CHECK(handle.resources().preparation_attempts == 1U);
    CHECK(handle.resources().cached_no_method_count == 1U);
  }
}

TEST_CASE("Should retry provider preparation when a transient library failure "
          "occurs") {
  // Given: the same immutable descriptor-only problem; preparation neither
  // reads operand addresses nor executes a matmul.
  const auto product = no_method_product(nullptr, nullptr, nullptr);
  backend::detail::HipBlasLtHandle transient;
  transient.inject_preparation_library_failure_once();
  // When: a transient failure reaches the actual uncached preparation boundary.
  support::require_backend_error(
      [&] { transient.prepare(product); },
      backend::DeviceBackendErrorCode::library_failure);
  CHECK(transient.resources().preparation_attempts == 1U);
  CHECK(transient.resources().cached_no_method_count == 0U);
  // Then: retry performs the real search, retaining only its complete no-method
  // refusal; repeated refusals do not search again.
  for (const auto round : {0U, 1U}) {
    CAPTURE(round);
    support::require_backend_error(
        [&] { transient.prepare(product); },
        backend::DeviceBackendErrorCode::provider_problem_unsupported);
    CHECK(transient.resources().preparation_attempts == 2U);
    CHECK(transient.resources().cached_no_method_count == 1U);
  }
}

TEST_CASE("Should continue complete search when a heuristic candidate rejects "
          "its method") {
  // Given: usable, ordinary rejected, and genuine failing vendor result states.
  const std::array failures{HIPBLAS_STATUS_ALLOC_FAILED,
                            HIPBLAS_STATUS_INVALID_VALUE,
                            HIPBLAS_STATUS_EXECUTION_FAILED};
  // When: the same production classifier reads each candidate state.
  const bool usable =
      backend::detail::heuristic_method_usable(HIPBLAS_STATUS_SUCCESS);
  const bool rejected =
      backend::detail::heuristic_method_usable(HIPBLAS_STATUS_NOT_SUPPORTED);
  // Then: rejection continues search, but genuine failures cannot reroute.
  CHECK(usable);
  CHECK_FALSE(rejected);
  for (const auto status : failures) {
    support::require_backend_error(
        [&] {
          static_cast<void>(backend::detail::heuristic_method_usable(status));
        },
        backend::DeviceBackendErrorCode::library_failure);
  }
}

TEST_CASE("Should refuse nonfinite bf16 products when an input or a store is "
          "not finite") {
  // Given: a NaN logical input, and exact sums whose single bf16 store rounds
  // past the largest finite bf16 value ((2 - 2^-8) * 2^127 ties to infinity).
  const std::array<std::uint16_t, 2U> nan_left{0x3F80, 0x7FC1};
  const std::array<std::uint16_t, 2U> overflow_left{0x7F7F, 0x7B00};
  const std::array<std::uint16_t, 2U> ones{0x3F80, 0x3F80};
  const bf16::MatrixStorage nan_input(nan_left, 1U, 2U,
                                      bf16::MatrixLayout::row_major);
  const bf16::MatrixStorage column(ones, 2U, 1U, bf16::MatrixLayout::row_major);
  auto &executor = support::device_executor();

  // When: the provider receives each nonfinite case.
  const auto execution = bf16::provider_execution();
  {
    INFO("phase: NaN logical-input guard");
    // Then: the typed nonfinite guard refuses with no published result.
    support::require_nonfinite_error([&] {
      static_cast<void>(executor.matrix_multiplication(
          nan_input.view(), column.view(), execution));
    });
  }
  // Use the supported 19x37 * 37x23 direct shape with a two-term sum and zero
  // padding to exercise BF16 store overflow against a finite FP32 store.
  std::vector<std::uint16_t> wide_left(output_rows * shared_dimension, 0U);
  std::vector<std::uint16_t> wide_right(shared_dimension * output_columns, 0U);
  for (std::uint64_t row = 0U; row < output_rows; ++row) {
    wide_left.at(row * shared_dimension) = overflow_left[0U];
    wide_left.at((row * shared_dimension) + 1U) = overflow_left[1U];
  }
  for (std::uint64_t column_index = 0U; column_index < output_columns;
       ++column_index) {
    wide_right.at(column_index) = 0x3F80U;
    wide_right.at(output_columns + column_index) = 0x3F80U;
  }
  const bf16::MatrixStorage wide_input(wide_left, output_rows, shared_dimension,
                                       bf16::MatrixLayout::row_major);
  const bf16::MatrixStorage wide_column(wide_right, shared_dimension,
                                        output_columns,
                                        bf16::MatrixLayout::row_major);
  {
    INFO("phase: supported direct BF16 output-store overflow guard");
    support::require_nonfinite_error([&] {
      static_cast<void>(executor.matrix_multiplication(
          wide_input.view(), wide_column.view(), execution));
    });
  }
  INFO("phase: supported direct FP32-store positive control");
  const auto wide = executor.matrix_weight_gradient(
      wide_input.view(), wide_column.view(), execution);
  CHECK(wide.result.values().size() == output_rows * output_columns);
  CHECK(std::ranges::all_of(wide.result.values(),
                            [](float value) { return std::isfinite(value); }));
}

TEST_CASE("Should preserve the vendor leading dimension bound when converted") {
  // Given: the exact largest representable vendor dimension.
  constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
  // When: the dimension is representable, or exceeds the vendor ABI.
  // Then: no narrowing or changed refusal is hidden by layout preparation.
  CHECK(backend::detail::checked_provider_leading_dimension(
            static_cast<std::uint64_t>(maximum)) == maximum);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(backend::detail::checked_provider_leading_dimension(
          static_cast<std::uint64_t>(maximum) + 1U)),
      "result leading dimension exceeds hipBLASLt",
      backend::DeviceBackendError);
}

} // namespace
