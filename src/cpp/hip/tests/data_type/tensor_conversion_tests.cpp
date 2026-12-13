#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../../../test/tensor_layout_test_support.hpp"
#include "../../../test/tensor_value_test_support.hpp"
#include "../../../test/test_assertion_support.hpp"
#include "kamerton/contracts/tensor_view_descriptor.hpp"
#include "kamerton/dtypes/finite_validation.hpp"
#include "kamerton/dtypes/tensor_conversion.hpp"

namespace contracts = kamerton::contracts;
namespace dtypes = kamerton::dtypes;
namespace test_support = kamerton::test;

namespace {

using ArrayStorage = std::array<double, 1U>;
using VectorStorage = std::vector<double>;

template <typename Storage>
concept AdmitsLvalue =
    requires(Storage &storage, contracts::TensorViewDescriptor descriptor) {
      dtypes::TensorView<double>::admit(storage, descriptor);
    };

template <typename Storage>
concept MakesLvalueContiguous = requires(
    Storage &storage, const ::kamerton::configuration::TensorShape &shape) {
  dtypes::TensorView<double>::contiguous(storage, shape);
};

static_assert(!test_support::AdmitsTemporaryTensorView<
              dtypes::TensorView<double>, ArrayStorage,
              contracts::TensorViewDescriptor>);
static_assert(!test_support::AdmitsTemporaryTensorView<
              dtypes::TensorView<double>, const ArrayStorage,
              contracts::TensorViewDescriptor>);
static_assert(!test_support::AdmitsTemporaryTensorView<
              dtypes::TensorView<double>, VectorStorage,
              contracts::TensorViewDescriptor>);
static_assert(!test_support::AdmitsTemporaryTensorView<
              dtypes::TensorView<double>, const VectorStorage,
              contracts::TensorViewDescriptor>);
static_assert(!test_support::MakesTemporaryContiguousTensorView<
              dtypes::TensorView<double>, ArrayStorage,
              ::kamerton::configuration::TensorShape>);
static_assert(!test_support::MakesTemporaryContiguousTensorView<
              dtypes::TensorView<double>, const ArrayStorage,
              ::kamerton::configuration::TensorShape>);
static_assert(!test_support::MakesTemporaryContiguousTensorView<
              dtypes::TensorView<double>, VectorStorage,
              ::kamerton::configuration::TensorShape>);
static_assert(!test_support::MakesTemporaryContiguousTensorView<
              dtypes::TensorView<double>, const VectorStorage,
              ::kamerton::configuration::TensorShape>);
static_assert(AdmitsLvalue<ArrayStorage> && AdmitsLvalue<const ArrayStorage>);
static_assert(AdmitsLvalue<VectorStorage> && AdmitsLvalue<const VectorStorage>);
static_assert(MakesLvalueContiguous<ArrayStorage> &&
              MakesLvalueContiguous<const ArrayStorage>);
static_assert(MakesLvalueContiguous<VectorStorage> &&
              MakesLvalueContiguous<const VectorStorage>);

using test_support::expect;

void require_exact_conversions(const dtypes::TensorView<double> &source,
                               std::span<const float> expected) {
  const auto binary32 = dtypes::convert_tensor(source, dtypes::Binary32Bits{});
  const auto bfloat16 = dtypes::convert_tensor(source, dtypes::BFloat16Bits{});
  expect(std::equal(binary32.destination().values().begin(),
                    binary32.destination().values().end(), expected.begin(),
                    expected.end()),
         "binary32 tensor-conversion values mismatch");
  expect(bfloat16.destination().values().size() == expected.size(),
         "bfloat16 tensor-conversion extent mismatch");
  for (std::size_t index = 0U; index < expected.size(); ++index) {
    const std::uint16_t expected_bits = static_cast<std::uint16_t>(
        std::bit_cast<std::uint32_t>(expected[index]) >> 16U);
    expect(bfloat16.destination().values()[index].bits() == expected_bits,
           "bfloat16 tensor-conversion value mismatch");
  }

  const auto binary32_view = binary32.destination().view();
  const auto bfloat16_view = bfloat16.destination().view();
  expect(binary32_view.descriptor().view_class() ==
                 contracts::TensorViewClass::contiguous_zero_offset_row_major &&
             bfloat16_view.descriptor().view_class() ==
                 contracts::TensorViewClass::contiguous_zero_offset_row_major,
         "tensor-conversion result is not canonical contiguous storage");
  expect(binary32_view.descriptor().storage_identity() !=
                 source.descriptor().storage_identity() &&
             bfloat16_view.descriptor().storage_identity() !=
                 source.descriptor().storage_identity(),
         "tensor-conversion result aliases its source");
  expect(binary32.executed_route() == dtypes::TensorConversionRoute::
                                          binary64_to_binary32_direct_rne_v1 &&
             bfloat16.executed_route() ==
                 dtypes::TensorConversionRoute::
                     binary64_to_bfloat16_direct_rne_v1 &&
             binary32.materialization_count() == 0U &&
             bfloat16.materialization_count() == 0U,
         "tensor-conversion route disclosure mismatch");
  expect(dtypes::identifier(binary32.executed_route()) ==
                 "fp64_to_fp32_direct_rne_v1" &&
             dtypes::identifier(bfloat16.executed_route()) ==
                 "fp64_to_bf16_direct_rne_v1",
         "tensor-conversion route identifier mismatch");
}

TEST_CASE(
    "Should return fresh exact result when every layout class is converted") {
  // Given: all four admitted LAYOUT-001 view classes over exact binary64 values
  const std::array<float, 4U> expected{1.0F, 2.0F, 3.0F, 4.0F};

  const std::array<double, 1U> scalar_storage{1.0};
  const ::kamerton::configuration::TensorShape scalar_shape(
      std::array<std::uint64_t, 0U>{});
  const auto scalar =
      dtypes::TensorView<double>::contiguous(scalar_storage, scalar_shape);

  const std::array<double, 4U> logical{1.0, 2.0, 3.0, 4.0};
  const std::vector<double> offset_storage =
      test_support::offset_storage_values<double>(logical, -1.0);
  const auto offset = dtypes::TensorView<double>::admit(
      offset_storage, test_support::offset_vector_descriptor(
                          4U, offset_storage.size(),
                          contracts::StorageIdentity::for_owner(offset_storage),
                          contracts::ElementDataType::binary64));

  const std::vector<double> transposed_storage =
      test_support::transposed_matrix_values<double>(logical, 2U, 2U);
  const auto transposed = dtypes::TensorView<double>::admit(
      transposed_storage,
      test_support::transposed_matrix_descriptor(
          2U, 2U, transposed_storage.size(),
          contracts::StorageIdentity::for_owner(transposed_storage),
          contracts::ElementDataType::binary64));

  const std::vector<double> strided_storage =
      test_support::strided_storage_values<double>(logical, -1.0);
  const auto strided = dtypes::TensorView<double>::admit(
      strided_storage,
      test_support::strided_matrix_descriptor(
          2U, 2U, strided_storage.size(),
          contracts::StorageIdentity::for_owner(strided_storage),
          contracts::ElementDataType::binary64));

  // When: every view is traversed directly through both conversion routes.
  // Then: fresh route-exact results preserve logical row-major order.
  require_exact_conversions(scalar, std::span(expected).first(1U));
  require_exact_conversions(offset, expected);
  require_exact_conversions(transposed, expected);
  require_exact_conversions(strided, expected);
  expect(
      offset.descriptor().view_class() ==
              contracts::TensorViewClass::offset_contiguous &&
          transposed.descriptor().view_class() ==
              contracts::TensorViewClass::transposed_or_permuted_zero_offset &&
          strided.descriptor().view_class() ==
              contracts::TensorViewClass::strided_noncontiguous,
      "source view classification mismatch");
}

TEST_CASE("Should expose no result when late tensor conversion is nonfinite") {
  // Given: sources whose final element is non-finite after input or output
  // conversion
  std::array<double, 3U> nonfinite_source{
      1.0, 2.0, std::bit_cast<double>(0x7ff8'0000'0000'0001ULL)};
  std::array<double, 3U> overflow_source{
      1.0, 2.0, std::bit_cast<double>(0x47ef'f000'0000'0000ULL)};
  const ::kamerton::configuration::TensorShape shape(
      std::array<std::uint64_t, 1U>{3U});
  const auto nonfinite =
      dtypes::TensorView<double>::contiguous(nonfinite_source, shape);
  const auto overflow =
      dtypes::TensorView<double>::contiguous(overflow_source, shape);
  const auto bit_snapshot = [](const std::array<double, 3U> &source) {
    return std::array<std::uint64_t, 3U>{
        std::bit_cast<std::uint64_t>(source[0]),
        std::bit_cast<std::uint64_t>(source[1]),
        std::bit_cast<std::uint64_t>(source[2])};
  };
  const auto nonfinite_snapshot = bit_snapshot(nonfinite_source);
  const auto overflow_snapshot = bit_snapshot(overflow_source);
  std::optional<dtypes::TensorConversionResult<float>> binary32_result;
  std::optional<dtypes::TensorConversionResult<dtypes::BFloat16>>
      bfloat16_result;

  // When: each failure occurs only at the final logical element
  // Then: neither route exposes a partial result or mutates borrowed source
  // storage
  test_support::expect_throws<dtypes::NonFiniteError>(
      [&] {
        binary32_result.emplace(
            dtypes::convert_tensor(nonfinite, dtypes::Binary32Bits{}));
      },
      "late binary64 non-finite source was admitted");
  test_support::expect_throws<dtypes::NonFiniteError>(
      [&] {
        bfloat16_result.emplace(
            dtypes::convert_tensor(overflow, dtypes::BFloat16Bits{}));
      },
      "late bfloat16 finite overflow was admitted");
  expect(!binary32_result.has_value() && !bfloat16_result.has_value(),
         "failed tensor conversion exposed a partial result");
  expect(bit_snapshot(nonfinite_source) == nonfinite_snapshot &&
             bit_snapshot(overflow_source) == overflow_snapshot,
         "failed tensor conversion mutated source storage");
}

TEST_CASE("Should distinguish storage identities when equal-content owners are "
          "live") {
  // Given: distinct live objects with equal bytes and a const alias of one
  // owner.
  std::array<double, 2U> first{1.0, 2.0};
  const std::array<double, 2U> second{1.0, 2.0};
  const auto &alias = first;
  // When: descriptors retain opaque owner identities through normal pointer
  // conversion.
  const auto first_identity = contracts::StorageIdentity::for_owner(first);
  const auto alias_identity = contracts::StorageIdentity::for_owner(alias);
  const auto second_identity = contracts::StorageIdentity::for_owner(second);
  // Then: repeated ownership agrees, while equal contents do not authorize
  // aliasing.
  CHECK(first_identity == alias_identity);
  CHECK(first_identity != second_identity);
  first[0U] = 3.0;
  CHECK(first_identity == contracts::StorageIdentity::for_owner(first));
}

TEST_CASE("Should refuse descriptor when layout or storage authentication is "
          "invalid") {
  // Given: valid storage plus overlapping, overflowing, forged, and
  // dtype-mismatched descriptors
  const std::array<double, 4U> storage{1.0, 2.0, 3.0, 4.0};
  const std::array<double, 4U> other_storage{1.0, 2.0, 3.0, 4.0};
  const ::kamerton::configuration::TensorShape shape(
      std::array<std::uint64_t, 2U>{2U, 2U});
  const std::array<std::uint64_t, 2U> overlap_strides{1U, 1U};
  const std::array<std::uint8_t, 2U> axes{0U, 1U};
  const std::array<std::uint64_t, 2U> steps{1U, 1U};
  const auto identity = contracts::NormalizedLayoutTransform(axes, steps);
  const auto valid = contracts::TensorViewDescriptor::contiguous(
      shape, storage.size(), contracts::StorageIdentity::for_owner(storage),
      contracts::ElementDataType::binary64);
  const auto wrong_dtype = contracts::TensorViewDescriptor::contiguous(
      shape, storage.size(), contracts::StorageIdentity::for_owner(storage),
      contracts::ElementDataType::bfloat16);
  const ::kamerton::configuration::TensorShape overflow_shape(
      std::array<std::uint64_t, 1U>{2U});
  const std::array<std::uint64_t, 1U> overflow_stride{
      std::numeric_limits<std::uint64_t>::max()};
  const std::array<std::uint8_t, 1U> overflow_axis{0U};

  // When: each invalid descriptor or borrow crosses the public view boundary
  // Then: validation refuses it before any logical element can be read
  test_support::expect_throws<std::invalid_argument, std::overflow_error>(
      [&] {
        static_cast<void>(contracts::TensorViewDescriptor(
            shape, overlap_strides, 0U, storage.size(),
            contracts::StorageIdentity::for_owner(storage), axes, identity,
            contracts::ElementDataType::binary64));
      },
      "overlapping tensor view was admitted");
  test_support::expect_throws<std::invalid_argument, std::overflow_error>(
      [&] {
        static_cast<void>(contracts::TensorViewDescriptor(
            overflow_shape, overflow_stride, 1U,
            std::numeric_limits<std::uint64_t>::max(),
            contracts::StorageIdentity::for_owner(storage), overflow_axis,
            contracts::NormalizedLayoutTransform::identity(1U),
            contracts::ElementDataType::binary64));
      },
      "overflowing tensor view was admitted");
  test_support::expect_throws<std::invalid_argument, std::overflow_error>(
      [&] {
        static_cast<void>(
            dtypes::TensorView<double>::admit(other_storage, valid));
      },
      "forged storage identity was admitted");
  test_support::expect_throws<std::invalid_argument, std::overflow_error>(
      [&] {
        static_cast<void>(
            dtypes::TensorView<double>::admit(storage, wrong_dtype));
      },
      "mismatched tensor-view dtype was admitted");
}

TEST_CASE(
    "Should refuse tensor when nonfinite value occupies a strided position") {
  // Given: a valid strided binary32 view with a NaN at its last logical
  // position
  const std::array<float, 7U> storage{1.0F,
                                      -1.0F,
                                      2.0F,
                                      -1.0F,
                                      3.0F,
                                      -1.0F,
                                      std::bit_cast<float>(0x7fc0'0001U)};
  const auto descriptor = test_support::strided_matrix_descriptor(
      2U, 2U, storage.size(), contracts::StorageIdentity::for_owner(storage),
      contracts::ElementDataType::binary32);
  const auto view = dtypes::TensorView<float>::admit(storage, descriptor);

  // When: finite validation traverses the complete logical tensor
  // Then: the non-finite value is refused without materializing the view
  test_support::expect_throws<dtypes::NonFiniteError>(
      [&] { dtypes::validate_finite(view); },
      "strided non-finite tensor value was admitted");
}

TEST_CASE("Should keep borrow valid when lvalue owner outlives view") {
  // Given: mutable and const lvalue owners for both supported storage shapes.
  std::array<double, 2U> array_storage{1.0, 2.0};
  const std::array<double, 2U> const_array_storage{3.0, 4.0};
  std::vector<double> vector_storage{5.0, 6.0};
  const std::vector<double> const_vector_storage{7.0, 8.0};
  const ::kamerton::configuration::TensorShape shape(
      std::array<std::uint64_t, 1U>{2U});
  const auto array_descriptor = contracts::TensorViewDescriptor::contiguous(
      shape, array_storage.size(),
      contracts::StorageIdentity::for_owner(array_storage),
      contracts::ElementDataType::binary64);
  const auto vector_descriptor = contracts::TensorViewDescriptor::contiguous(
      shape, const_vector_storage.size(),
      contracts::StorageIdentity::for_owner(const_vector_storage),
      contracts::ElementDataType::binary64);

  // When: every surviving lvalue form creates a view that is read afterward.
  const auto admitted_array =
      dtypes::TensorView<double>::admit(array_storage, array_descriptor);
  const auto admitted_const_vector = dtypes::TensorView<double>::admit(
      const_vector_storage, vector_descriptor);
  const auto contiguous_vector =
      dtypes::TensorView<double>::contiguous(vector_storage, shape);
  const auto contiguous_const_array =
      dtypes::TensorView<double>::contiguous(const_array_storage, shape);
  constexpr std::array<std::uint64_t, 1U> second_element{1U};

  // Then: the lvalue-backed spans remain valid for their owners' lifetimes.
  expect(admitted_array.value_at(second_element) == 2.0 &&
             admitted_const_vector.value_at(second_element) == 8.0 &&
             contiguous_vector.value_at(second_element) == 6.0 &&
             contiguous_const_array.value_at(second_element) == 4.0,
         "lvalue-backed tensor view did not retain a valid borrow");
}

} // namespace
