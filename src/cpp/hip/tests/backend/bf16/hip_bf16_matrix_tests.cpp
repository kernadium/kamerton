#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../../../source/backend/matrix_multiplication/hipblaslt_matrix_route.hpp"
#include "../hip_device_test_support.hpp"
#include "hip_bf16_test_support.hpp"

namespace configuration = kamerton::configuration;
namespace dtypes = kamerton::dtypes;
namespace support = kamerton::hip::backend::test_support;
namespace bf16 = kamerton::hip::backend::test_support::bf16;
namespace backend = kamerton::hip::backend;

namespace {

using dtypes::BFloat16;

TEST_CASE("Should refuse narrow FP32 weight gradients with a named hipBLASLt "
          "error when output columns are below eight") {
  // Given: non-scalar BF16 weight-gradient products whose output columns are
  // below 8 (3x2 * 2x2 and 2x2 * 2x7), for which hipBLASLt has no FP32-store
  // method on gfx1151.
  const std::vector<std::uint16_t> narrow_left_a(6U, 0x3F80U);
  const std::vector<std::uint16_t> narrow_right_a(4U, 0x3F80U);
  const bf16::MatrixStorage left_a(narrow_left_a, 3U, 2U,
                                   bf16::MatrixLayout::column_major);
  const bf16::MatrixStorage right_a(narrow_right_a, 2U, 2U,
                                    bf16::MatrixLayout::row_major);

  const std::vector<std::uint16_t> narrow_left_b(4U, 0x3F80U);
  const std::vector<std::uint16_t> narrow_right_b(14U, 0x3F80U);
  const bf16::MatrixStorage left_b(narrow_left_b, 2U, 2U,
                                   bf16::MatrixLayout::row_major);
  const bf16::MatrixStorage right_b(narrow_right_b, 2U, 7U,
                                    bf16::MatrixLayout::row_major);

  const auto require_named_refusal = [&](const auto &left, const auto &right,
                                         std::string_view expected_shape) {
    try {
      static_cast<void>(support::device_executor().matrix_weight_gradient(
          left.view(), right.view(), bf16::provider_execution()));
      FAIL("narrow FP32 weight gradient unexpectedly succeeded");
    } catch (const backend::DeviceBackendError &error) {
      CHECK(error.code() ==
            backend::DeviceBackendErrorCode::provider_problem_unsupported);
      const std::string_view message(error.what());
      CHECK(message.find("below 8") != std::string_view::npos);
      CHECK(message.find("gfx1151") != std::string_view::npos);
      CHECK(message.find(expected_shape) != std::string_view::npos);
    }
  };

  // When: both narrow FP32-store products reach the device executor.
  // Then: each fails closed with provider_problem_unsupported naming the
  // width-below-8 limitation and exact product shape without any fallback.
  require_named_refusal(left_a, right_a, "3x2 * 2x2 -> FP32");
  require_named_refusal(left_b, right_b, "2x2 * 2x7 -> FP32");
}

TEST_CASE("Should bind only scalar provider products TN when descriptor "
          "normalization preserves physical storage") {
  // Given: every original transpose pair and scalar/non-scalar extents.
  namespace detail = backend::detail;
  constexpr std::array operations{detail::ProviderOperation::none,
                                  detail::ProviderOperation::transpose};
  constexpr std::array<std::array<std::uint64_t, 3U>, 5U> extents{
      {{1U, 1U, 1U}, {2U, 1U, 1U}, {1U, 2U, 1U}, {1U, 1U, 2U}, {2U, 2U, 2U}}};
  const std::uint16_t left = 0x3F80U, right = 0x4000U, bias = 0U;
  float result = 0.0F;
  for (const auto &extent : extents) {
    for (const auto first : operations) {
      for (const auto second : operations) {
        const bool first_transposed =
            first == detail::ProviderOperation::transpose;
        const bool second_transposed =
            second == detail::ProviderOperation::transpose;
        const detail::HipBlasLtMatrixProduct original{
            .left = {.values = &left,
                     .operation = second,
                     .stored_rows = second_transposed ? extent[0U] : extent[2U],
                     .stored_columns =
                         second_transposed ? extent[2U] : extent[0U],
                     .leading_dimension = 7},
            .right = {.values = &right,
                      .operation = first,
                      .stored_rows = first_transposed ? extent[2U] : extent[1U],
                      .stored_columns =
                          first_transposed ? extent[1U] : extent[2U],
                      .leading_dimension = 9},
            .output_rows = extent[0U],
            .output_columns = extent[1U],
            .shared_dimension = extent[2U],
            .result = &result,
            .result_type = detail::ProviderResultType::fp32,
            .bias = &bias,
        };
        // When: the same pure binding used by the production descriptor runs.
        const auto effective =
            detail::scalar_equivalent_provider_product(original);
        // Then: only the entirely scalar product normalizes operations to TN.
        const bool scalar = extent == extents.front();
        CHECK(effective.right.operation ==
              (scalar ? detail::ProviderOperation::transpose : first));
        CHECK(effective.left.operation ==
              (scalar ? detail::ProviderOperation::none : second));
        CHECK(effective.left.values == original.left.values);
        CHECK(effective.right.values == original.right.values);
        CHECK(effective.result == original.result);
        CHECK(effective.bias == original.bias);
        CHECK(effective.left.stored_rows == original.left.stored_rows);
        CHECK(effective.left.stored_columns == original.left.stored_columns);
        CHECK(effective.right.stored_rows == original.right.stored_rows);
        CHECK(effective.right.stored_columns == original.right.stored_columns);
        CHECK(effective.left.leading_dimension ==
              original.left.leading_dimension);
        CHECK(effective.right.leading_dimension ==
              original.right.leading_dimension);
        CHECK(effective.output_rows == original.output_rows);
        CHECK(effective.output_columns == original.output_columns);
        CHECK(effective.shared_dimension == original.shared_dimension);
        CHECK(effective.result_type == original.result_type);
      }
    }
  }
  // A logical scalar over a non-scalar stored operand must not normalize.
  constexpr std::array<std::array<std::uint64_t, 4U>, 4U> stored_extents{
      {{2U, 1U, 1U, 1U}, {1U, 2U, 1U, 1U}, {1U, 1U, 2U, 1U}, {1U, 1U, 1U, 2U}}};
  for (const auto &extent : stored_extents) {
    detail::HipBlasLtMatrixProduct original{
        .output_rows = 1U, .output_columns = 1U, .shared_dimension = 1U};
    original.left.stored_rows = extent[0U];
    original.left.stored_columns = extent[1U];
    original.right.stored_rows = extent[2U];
    original.right.stored_columns = extent[3U];
    const auto effective = detail::scalar_equivalent_provider_product(original);
    CHECK(effective.left.operation == original.left.operation);
    CHECK(effective.right.operation == original.right.operation);
  }
}

struct StoreKnownAnswer final {
  std::string_view case_id;
  // The exact sum lies at least 2^-12 (relative) from every bf16 midpoint, so
  // the provider's measured binary32 accumulation variation (a few ulps,
  // TOL-001 engine_side) cannot move it across a rounding boundary when
  // provider_robust is true.
  std::array<std::uint16_t, 4U> left;
  std::array<std::uint16_t, 4U> right;
  std::uint16_t expected;
  bool provider_robust;
};

constexpr std::array<std::uint16_t, 4U> three_ones{0x3F80, 0x3F80, 0x3F80, 0};

// Derived: each expected code is the round-to-nearest-even bf16 value of the
// exact sum (2^-133 is the bf16 subnormal quantum).
constexpr std::array<StoreKnownAnswer, 11U> store_known_answers{{
    {"tie_to_even_down_1_plus_2e-8",
     {0x3F80, 0x3B80, 0, 0},
     {0x3F80, 0x3F80, 0, 0},
     0x3F80,
     false},
    {"tie_to_even_up_1_plus_2e-7_plus_2e-8",
     {0x3F80, 0x3C00, 0x3B80, 0},
     three_ones,
     0x3F82,
     false},
    {"above_midpoint_1_plus_2e-8_plus_2e-16",
     {0x3F80, 0x3B80, 0x3780, 0},
     three_ones,
     0x3F81,
     false},
    {"negative_tie_to_even_up",
     {0xBF80, 0xBC00, 0xBB80, 0},
     three_ones,
     0xBF82,
     false},
    {"subnormal_tie_to_even_2e-130_plus_2e-134",
     {0x1F00, 0x1E00, 0, 0},
     {0x1F00, 0x1E00, 0, 0},
     0x0008,
     false},
    {"subnormal_above_midpoint_plus_2e-140",
     {0x1F00, 0x1E00, 0x1C80, 0},
     {0x1F00, 0x1E00, 0x1C80, 0},
     0x0009,
     false},
    {"direct_up_1_plus_2e-8_plus_2e-12",
     {0x3F80, 0x3B80, 0x3980, 0},
     three_ones,
     0x3F81,
     true},
    {"direct_down_1_plus_3x2e-10",
     {0x3F80, 0x3B00, 0x3A80, 0},
     three_ones,
     0x3F80,
     true},
    {"negative_direct_up_1_plus_2e-8_plus_2e-12",
     {0xBF80, 0xBB80, 0xB980, 0},
     three_ones,
     0xBF81,
     true},
    {"carry_into_exponent_2_minus_2e-7_plus_2e-8_plus_2e-12",
     {0x3FFF, 0x3B80, 0x3980, 0},
     three_ones,
     0x4000,
     true},
    {"below_midpoint_1_plus_7x2e-11",
     {0x3F80, 0x3B00, 0x3A80, 0x3A00},
     {0x3F80, 0x3F80, 0x3F80, 0x3F80},
     0x3F80,
     true},
}};

[[nodiscard]] std::vector<std::uint16_t>
known_answer_diagonal(const configuration::ExecutionConfiguration &execution) {
  // Row i of the left operand and column i of the right operand hold case i,
  // so result[i,i] is case i's exact dot product.
  constexpr std::size_t cases = store_known_answers.size();
  std::vector<std::uint16_t> left(cases * 4U);
  std::vector<std::uint16_t> right(4U * cases);
  for (std::size_t index = 0U; index < cases; ++index) {
    for (std::size_t shared = 0U; shared < 4U; ++shared) {
      left.at((index * 4U) + shared) =
          store_known_answers.at(index).left.at(shared);
      right.at((shared * cases) + index) =
          store_known_answers.at(index).right.at(shared);
    }
  }
  const bf16::MatrixStorage left_storage(left, cases, 4U,
                                         bf16::MatrixLayout::row_major);
  const bf16::MatrixStorage right_storage(right, 4U, cases,
                                          bf16::MatrixLayout::row_major);
  const auto product = support::device_executor().matrix_multiplication(
      left_storage.view(), right_storage.view(), execution);
  const auto codes = bf16::codes_of(product.result.values());
  std::vector<std::uint16_t> diagonal;
  diagonal.reserve(cases);
  for (std::size_t index = 0U; index < cases; ++index) {
    diagonal.push_back(codes.at((index * cases) + index));
  }
  return diagonal;
}

TEST_CASE("Should preserve midpoint controls when hipBLASLt stores robust "
          "known answers") {
  // Given: exact midpoint, negative, carrying and subnormal cases.
  // When: the provider executes the eleven-case diagonal product.
  const auto provider = known_answer_diagonal(bf16::provider_execution());

  // Then: all five provider-robust known answers agree with their derived
  // round-to-nearest-even bf16 codes.
  std::vector<std::string_view> provider_disagreements;
  for (std::size_t index = 0U; index < store_known_answers.size(); ++index) {
    const auto &known_answer = store_known_answers.at(index);
    if (known_answer.provider_robust &&
        provider.at(index) != known_answer.expected) {
      provider_disagreements.push_back(known_answer.case_id);
    }
  }
  CHECK(provider_disagreements.empty());
}

TEST_CASE("Should canonicalize contiguous one-row and one-column BF16 operands "
          "to non-transposed hipBLASLt descriptors when either axis has unit "
          "stride") {
  // Given: a 1-row short-stride view (1x16, row_stride=1, col_stride=1), a
  // column-major R x 1 view (16x1, row_stride=1, col_stride=16), a genuine 2D
  // column-major view (4x3), and a non-unit-stride view.
  namespace detail = backend::detail;
  const std::uint16_t base = 0x3F80U;

  // When: the shared canonical_bf16_operand helper maps each view.
  const auto one_row = detail::canonical_bf16_operand({
      .values = &base,
      .rows = 1U,
      .columns = 16U,
      .row_stride = 1U,
      .column_stride = 1U,
  });
  const auto one_column = detail::canonical_bf16_operand({
      .values = &base,
      .rows = 16U,
      .columns = 1U,
      .row_stride = 1U,
      .column_stride = 16U,
  });
  const auto two_d_column_major = detail::canonical_bf16_operand({
      .values = &base,
      .rows = 4U,
      .columns = 3U,
      .row_stride = 1U,
      .column_stride = 4U,
  });
  const auto non_unit = detail::canonical_bf16_operand({
      .values = &base,
      .rows = 4U,
      .columns = 3U,
      .row_stride = 2U,
      .column_stride = 2U,
  });

  // Then: both 1-row and 1-column views normalize to ProviderOperation::none
  // with canonical leading dimensions, genuine 2D column-major stays
  // transposed, and non-unit-stride views refuse.
  REQUIRE(one_row.has_value());
  CHECK(one_row->operand.operation == detail::ProviderOperation::none);
  CHECK(one_row->operand.stored_rows == 16U);
  CHECK(one_row->operand.stored_columns == 1U);
  CHECK(one_row->operand.leading_dimension == 16);

  REQUIRE(one_column.has_value());
  CHECK(one_column->operand.operation == detail::ProviderOperation::none);
  CHECK(one_column->operand.stored_rows == 1U);
  CHECK(one_column->operand.stored_columns == 16U);
  CHECK(one_column->operand.leading_dimension == 1);
  CHECK(one_column->storage_order == backend::MatrixStorageOrder::column_major);

  REQUIRE(two_d_column_major.has_value());
  CHECK(two_d_column_major->operand.operation ==
        detail::ProviderOperation::transpose);
  CHECK(two_d_column_major->operand.stored_rows == 4U);
  CHECK(two_d_column_major->operand.stored_columns == 3U);
  CHECK(two_d_column_major->operand.leading_dimension == 4);

  CHECK_FALSE(non_unit.has_value());
}

TEST_CASE("Should execute canonicalized one-row and one-column FP32 weight "
          "gradients directly on hipBLASLt when gfx1151 runs") {
  // Given: (1) a 1-row short-stride left operand (1x16, strides={1,1}) times a
  // 16x8 row-major right operand, and (2) a column-major 8x1 left operand
  // (strides={1,8}) times a 1x8 row-major right operand, both with exact dyadic
  // values producing exact FP32 outputs.
  const auto exact_bf16 = [](float value) noexcept {
    return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >>
                                      16U);
  };
  const std::vector<BFloat16> one_row_left_storage(
      16U, BFloat16::from_bits(exact_bf16(1.0F)));
  const auto one_row_left_view = dtypes::TensorView<BFloat16>::admit(
      one_row_left_storage,
      kamerton::contracts::TensorViewDescriptor(
          configuration::TensorShape(std::array<std::uint64_t, 2U>{1U, 16U}),
          std::array<std::uint64_t, 2U>{1U, 1U}, 0U,
          one_row_left_storage.size(),
          kamerton::contracts::StorageIdentity::for_owner(one_row_left_storage),
          std::array<std::uint8_t, 2U>{0U, 1U},
          kamerton::contracts::NormalizedLayoutTransform(
              std::array<std::uint8_t, 2U>{0U, 1U},
              std::array<std::uint64_t, 2U>{1U, 1U}),
          kamerton::contracts::ElementDataType::bfloat16));
  std::vector<std::uint16_t> one_row_right_codes(16U * 8U, 0x0000U);
  for (std::size_t k = 0U; k < 16U; ++k) {
    for (std::size_t col = 0U; col < 8U; ++col) {
      one_row_right_codes[(k * 8U) + col] =
          exact_bf16(static_cast<float>(col + 1U));
    }
  }
  const bf16::MatrixStorage one_row_right(one_row_right_codes, 16U, 8U,
                                          bf16::MatrixLayout::row_major);

  std::vector<std::uint16_t> one_col_left_codes(8U, 0x0000U);
  std::vector<std::uint16_t> one_col_right_codes(8U, 0x0000U);
  for (std::size_t index = 0U; index < 8U; ++index) {
    one_col_left_codes[index] = exact_bf16(static_cast<float>(index + 1U));
    one_col_right_codes[index] = exact_bf16(static_cast<float>(index + 2U));
  }
  const bf16::MatrixStorage one_col_left(one_col_left_codes, 8U, 1U,
                                         bf16::MatrixLayout::column_major);
  const bf16::MatrixStorage one_col_right(one_col_right_codes, 1U, 8U,
                                          bf16::MatrixLayout::row_major);

  // When: both FP32-store weight-gradient products execute on the HIP device.
  const auto one_row_product =
      support::device_executor().matrix_weight_gradient(
          one_row_left_view, one_row_right.view(), bf16::provider_execution());
  const auto one_col_product =
      support::device_executor().matrix_weight_gradient(
          one_col_left.view(), one_col_right.view(),
          bf16::provider_execution());

  // Then: both shapes route directly to hipBLASLt and match their exact
  // independent FP32 derivations.
  CHECK(one_row_product.route.provider_id == "hipblaslt");
  CHECK(one_row_product.provider_solution.library == "hipblaslt");
  REQUIRE(one_row_product.result.values().size() == 8U);
  for (std::size_t col = 0U; col < 8U; ++col) {
    CHECK(one_row_product.result.values()[col] ==
          16.0F * static_cast<float>(col + 1U));
  }

  CHECK(one_col_product.route.provider_id == "hipblaslt");
  CHECK(one_col_product.provider_solution.library == "hipblaslt");
  REQUIRE(one_col_product.result.values().size() == 64U);
  for (std::size_t row = 0U; row < 8U; ++row) {
    for (std::size_t col = 0U; col < 8U; ++col) {
      CHECK(one_col_product.result.values()[(row * 8U) + col] ==
            static_cast<float>(row + 1U) * static_cast<float>(col + 2U));
    }
  }
}

} // namespace
