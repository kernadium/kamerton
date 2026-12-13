#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <variant>
#include <vector>

#include "../../../source/backend/dtype_conversion/dtype_conversion_kernel.hpp"
#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../../../source/backend/hip_device/hip_device_resources.hpp"
#include "../../../source/backend/hip_device/hip_device_validation.hpp"
#include "../../../source/backend/matrix_multiplication/hipblaslt_matrix_route.hpp"
#include "../../../source/backend/nonfinite_device_status/nonfinite_device_status.hpp"
#include "../hip_device_test_support.hpp"
#include "hip_bf16_test_support.hpp"

namespace backend = kamerton::hip::backend;
namespace contracts = kamerton::contracts;
namespace dtypes = kamerton::dtypes;
namespace support = kamerton::hip::backend::test_support;
namespace bf16 = kamerton::hip::backend::test_support::bf16;

namespace {

TEST_CASE("Should reject stale backend evidence when a live library version "
          "changes") {
  // Given: a synthetic trace-checked pair, not a claim about the live runtime.
  const backend::detail::BackendLibraryIdentity checked{{1U, 2U, 3U},
                                                        "fixture"};
  auto live = checked;
  // When: either version or the trace binding changes.
  const bool matching =
      backend::detail::backend_identity_matches_trace(live, checked);
  live.rocm[2U] = 4U;
  const bool stale_rocm =
      backend::detail::backend_identity_matches_trace(live, checked);
  live = checked;
  live.hipblaslt = "changed";
  const bool stale_hipblaslt =
      backend::detail::backend_identity_matches_trace(live, checked);
  // Then: only the exact nonempty pair may support backend records.
  CHECK(matching);
  CHECK_FALSE(stale_rocm);
  CHECK_FALSE(stale_hipblaslt);
  CHECK_FALSE(backend::detail::backend_identity_matches_trace(checked, {}));
}

using dtypes::BFloat16;

TEST_CASE("Should preserve a retained descriptor and extent when both storage "
          "types are projected") {
  // Given: an offset padded matrix and independent FP32/BF16 physical words.
  const std::array<float, 10U> values{};
  const std::array<std::uint16_t, 10U> codes{};
  const std::array<std::uint8_t, 2U> axes{0U, 1U};
  const auto matrix =
      support::view(values, std::array<std::uint64_t, 2U>{2U, 3U},
                    std::array<std::uint64_t, 2U>{5U, 1U}, 1U, axes,
                    contracts::NormalizedLayoutTransform::identity(2U));
  const auto &descriptor = matrix.descriptor();
  // When: the shared metadata helpers borrow addresses without device work.
  const auto fp32 =
      backend::detail::make_device_tensor_view(values.data(), descriptor);
  const auto bf16 =
      backend::detail::make_device_tensor_view(codes.data(), descriptor);
  const auto projected =
      backend::detail::project_device_matrix_view(values.data(), descriptor);
  // Then: dtype addresses, offsets, dimensions and all unused axes stay exact.
  CHECK(fp32.values.raw() == values.data());
  CHECK(bf16.codes == codes.data());
  CHECK(projected.values.raw() == values.data());
  CHECK(fp32.offset == 1U);
  CHECK(bf16.offset == 1U);
  CHECK(projected.offset == 1U);
  CHECK(projected.row_stride == 5U);
  CHECK(projected.column_stride == 1U);
  CHECK(fp32.rank == 2U);
  CHECK(bf16.rank == 2U);
  CHECK(fp32.dimensions == bf16.dimensions);
  CHECK(fp32.strides == bf16.strides);
  CHECK(fp32.dimensions[0U] == 2U);
  CHECK(fp32.dimensions[1U] == 3U);
  CHECK(fp32.strides[0U] == 5U);
  CHECK(fp32.strides[1U] == 1U);
  for (std::size_t axis = 2U; axis < fp32.dimensions.size(); ++axis) {
    CHECK(fp32.dimensions[axis] == 0U);
    CHECK(fp32.strides[axis] == 0U);
  }
  CHECK(backend::detail::native_element_count(descriptor.shape(), "matrix") ==
        6U);
  // When: a zero native extent is refused before allocation.
  // Then: the engine-owned extent error and role message are unchanged.
  try {
    static_cast<void>(backend::detail::native_extent(0U, "matrix"));
    FAIL("zero native extent was admitted");
  } catch (const backend::DeviceBackendError &error) {
    CHECK(error.code() == backend::DeviceBackendErrorCode::invalid_extent);
    CHECK(std::string_view(error.what()) == "matrix extent exceeds size_t");
  }
}

struct ConversionKnownAnswer final {
  std::string_view case_id;
  std::uint32_t source_bits;
  std::uint16_t expected;
};

// Derived: round-to-nearest-even bf16 codes of exact binary32 sources; the
// bf16 subnormal quantum is 2^-133.
constexpr std::array<ConversionKnownAnswer, 10U> conversion_known_answers{{
    {"exact_one", 0x3F80'0000U, 0x3F80},
    {"tie_to_even_down_1_plus_2e-8", 0x3F80'8000U, 0x3F80},
    {"tie_to_even_up_1_plus_3x2e-8", 0x3F81'8000U, 0x3F82},
    {"above_midpoint_by_one_binary32_ulp", 0x3F80'8001U, 0x3F81},
    {"below_midpoint_by_one_binary32_ulp", 0x3F80'7FFFU, 0x3F80},
    {"negative_tie_to_even_up", 0xBF81'8000U, 0xBF82},
    {"negative_zero", 0x8000'0000U, 0x8000},
    {"subnormal_tie_to_even_down_2e-134", 0x0000'8000U, 0x0000},
    {"subnormal_above_midpoint_2e-134_plus_2e-149", 0x0000'8001U, 0x0001},
    {"largest_finite_below_overflow_midpoint", 0x7F7F'7FFFU, 0x7F7F},
}};

TEST_CASE("Should round fp32 to bf16 to nearest even when the ordinary device "
          "conversion runs") {
  // Given: exact binary32 sources at, above, and below bf16 midpoints, in one
  // contiguous tensor and in a strided view with NaN padding.
  std::vector<float> sources;
  std::vector<float> strided_storage;
  for (const auto &known_answer : conversion_known_answers) {
    sources.push_back(std::bit_cast<float>(known_answer.source_bits));
    strided_storage.push_back(std::bit_cast<float>(known_answer.source_bits));
    strided_storage.push_back(std::bit_cast<float>(0x7FC0'0001U));
  }
  const ::kamerton::configuration::TensorShape shape(
      std::array<std::uint64_t, 1U>{conversion_known_answers.size()});
  const auto contiguous = dtypes::TensorView<float>::contiguous(sources, shape);
  const std::array<std::uint8_t, 1U> axis{0};
  const std::array<std::uint64_t, 1U> stride{2};
  const auto strided = dtypes::TensorView<float>::admit(
      strided_storage,
      contracts::TensorViewDescriptor(
          shape, stride, 0U, strided_storage.size(),
          contracts::StorageIdentity::for_owner(strided_storage), axis,
          contracts::NormalizedLayoutTransform(axis, stride),
          contracts::ElementDataType::binary32));

  // When: the ordinary device conversion runs on both views.
  auto &executor = support::device_executor();
  const auto first =
      executor.dtype_conversion_to_bf16(contiguous, bf16::provider_execution());
  const auto second =
      executor.dtype_conversion_to_bf16(strided, bf16::provider_execution());

  // Then: every code matches the independently derived code.
  std::vector<std::string_view> disagreements;
  for (std::size_t index = 0U; index < conversion_known_answers.size();
       ++index) {
    const auto &known_answer = conversion_known_answers.at(index);
    if (first.result.values()[index].bits() != known_answer.expected) {
      disagreements.push_back(known_answer.case_id);
    }
  }
  CHECK(disagreements.empty());
  bf16::require_same_codes(second.result.values(), first.result.values(),
                           "strided execution bf16 conversion");
  CHECK(first.route.numeric_route == "hip_dtype_conversion_fp32_to_bf16_rne");
  CHECK(first.route.reduction_route ==
        "direct_logical_traversal_no_reduction_no_floating_atomics");
  CHECK(first.route.contraction_policy == KAMERTON_FP_CONTRACT);
  CHECK(second.source_view_class ==
        contracts::TensorViewClass::strided_noncontiguous);
}

TEST_CASE("Should keep bf16 codes when the ordinary device conversion receives "
          "bf16") {
  // Given: bf16 codes including a subnormal and a negative zero.
  constexpr std::array<std::uint16_t, 4U> codes{0x3F81, 0x0001, 0x8000, 0xC2C8};
  const bf16::MatrixStorage source(
      codes, 2U, 2U, bf16::MatrixLayout::padded_offset_column_major);

  // When: the bf16-to-bf16 ordinary route runs.
  const auto result = support::device_executor().dtype_conversion_to_bf16(
      source.view(), bf16::provider_execution());

  // Then: the canonical row-major codes equal the logical source codes.
  CHECK(bf16::codes_of(result.result.values()) ==
        std::vector<std::uint16_t>(codes.begin(), codes.end()));
  CHECK(result.route.numeric_route == "hip_dtype_conversion_bf16_to_bf16");
  CHECK(result.route.reduction_route ==
        "direct_logical_traversal_no_reduction_no_floating_atomics");
  CHECK(result.route.contraction_policy == KAMERTON_FP_CONTRACT);
}

TEST_CASE("Should refuse the bf16 device conversion when the store or the "
          "identity is invalid") {
  // Given: the largest finite binary32 value, which rounds past the largest
  // finite bf16, and unsupported fp32 and unknown-provider identities.
  const std::array<float, 1U> overflow{std::numeric_limits<float>::max()};
  const auto source =
      support::contiguous(overflow, std::array<std::uint64_t, 1U>{1});
  auto &executor = support::device_executor();

  // When: each case reaches the execution bf16 conversion.
  // Then: the overflowing store is a nonfinite refusal and unsupported
  // identities produce typed configuration refusals.
  support::require_nonfinite_error([&] {
    static_cast<void>(
        executor.dtype_conversion_to_bf16(source, bf16::provider_execution()));
  });
  support::require_backend_error(
      [&] {
        static_cast<void>(executor.dtype_conversion_to_bf16(
            source, support::device_execution("hipblaslt")));
      },
      backend::DeviceBackendErrorCode::unsupported_execution_configuration);
  support::require_backend_error(
      [&] {
        static_cast<void>(executor.dtype_conversion_to_bf16(
            source, support::device_execution(
                        "unknown_provider_a",
                        kamerton::configuration::NumericDataType::bf16)));
      },
      backend::DeviceBackendErrorCode::unsupported_execution_configuration);
}

[[nodiscard]] std::uint32_t
run_bf16_finite_scan(const std::vector<std::uint16_t> &codes,
                     std::size_t pointer_offset) {
  namespace device = backend::detail;
  const device::DeviceContext context;
  device::DeviceBuffer<std::uint16_t> buffer(codes.size());
  device::DeviceBuffer<std::uint32_t> status(1U);
  buffer.upload(codes, context.stream());
  status.zero(context.stream(), "bf16 finite scan test status");
  const auto *const scan_ptr = std::bit_cast<const std::uint16_t *>(
      std::bit_cast<std::uintptr_t>(buffer.data()) +
      (pointer_offset * sizeof(std::uint16_t)));
  device::launch_device_bf16_finite_scan(
      scan_ptr, codes.size() - pointer_offset, status.data(), context.stream());
  device::DeviceContext::require_successful_launch("bf16 finite scan test");
  std::array<std::uint32_t, 1U> observed{};
  std::vector<std::uint16_t> readback(codes.size(), 0U);
  status.download(observed, context.stream());
  buffer.download(readback, context.stream());
  context.synchronize();
  CHECK(readback == codes);
  return observed.front();
}

[[nodiscard]] std::uint32_t
run_fp32_finite_scan(const std::vector<std::uint32_t> &words,
                     std::size_t pointer_offset) {
  namespace device = backend::detail;
  const device::DeviceContext context;
  std::vector<float> values(words.size());
  for (std::size_t index = 0U; index < words.size(); ++index) {
    values[index] = std::bit_cast<float>(words[index]);
  }
  device::DeviceBuffer<float> buffer(values.size());
  device::DeviceBuffer<std::uint32_t> status(1U);
  buffer.upload(values, context.stream());
  status.zero(context.stream(), "fp32 finite scan test status");
  const auto *const scan_ptr = std::bit_cast<const float *>(
      std::bit_cast<std::uintptr_t>(buffer.data()) +
      (pointer_offset * sizeof(float)));
  device::launch_device_fp32_finite_scan(scan_ptr,
                                         values.size() - pointer_offset,
                                         status.data(), context.stream());
  device::DeviceContext::require_successful_launch("fp32 finite scan test");
  std::array<std::uint32_t, 1U> observed{};
  status.download(observed, context.stream());
  context.synchronize();
  return observed.front();
}

struct FiniteScanSweepBounds final {
  std::size_t max_length;
  std::size_t unaligned_poison_index;
  std::uint32_t expected_mask;
};

template <typename Word>
constexpr Word ieee_word_from_fp32(std::uint32_t fp32_bits) {
  if constexpr (sizeof(Word) == 2U) {
    return static_cast<Word>(fp32_bits >> 16U);
  } else {
    return static_cast<Word>(fp32_bits);
  }
}

template <typename Word, typename Runner>
void verify_finite_scan_cases(const FiniteScanSweepBounds &bounds,
                              const Runner &run_scan) {
  constexpr std::array<Word, 6U> finite_edges{
      ieee_word_from_fp32<Word>(0x0000'0000U),
      ieee_word_from_fp32<Word>(0x8000'0000U),
      static_cast<Word>(1U),
      static_cast<Word>(ieee_word_from_fp32<Word>(0x8000'0000U) | Word{1U}),
      static_cast<Word>(ieee_word_from_fp32<Word>(0x7F80'0000U) - Word{1U}),
      static_cast<Word>(ieee_word_from_fp32<Word>(0xFF80'0000U) - Word{1U}),
  };
  constexpr std::array<Word, 4U> nonfinite_values{
      ieee_word_from_fp32<Word>(0x7F80'0000U),
      ieee_word_from_fp32<Word>(0xFF80'0000U),
      ieee_word_from_fp32<Word>(0x7FC0'0000U),
      static_cast<Word>(ieee_word_from_fp32<Word>(0x7F80'0000U) | Word{1U}),
  };
  constexpr Word fill_word = ieee_word_from_fp32<Word>(0x3F80'0000U);
  for (std::size_t length = 1U; length <= bounds.max_length; ++length) {
    std::vector<Word> clean(length);
    for (std::size_t idx = 0U; idx < length; ++idx) {
      clean[idx] = finite_edges[idx % finite_edges.size()];
    }
    CHECK(run_scan(clean, 0U) == 0U);
  }
  std::vector<Word> clean_unaligned(bounds.max_length, fill_word);
  clean_unaligned[0U] = nonfinite_values[2U];
  CHECK(run_scan(clean_unaligned, 1U) == 0U);

  for (std::size_t pos = 0U; pos < bounds.max_length; ++pos) {
    std::vector<Word> poisoned(bounds.max_length, fill_word);
    poisoned[pos] = nonfinite_values[pos % nonfinite_values.size()];
    CHECK(run_scan(poisoned, 0U) == bounds.expected_mask);
  }
  for (const Word poison : nonfinite_values) {
    std::vector<Word> unaligned_poisoned(bounds.max_length, fill_word);
    unaligned_poisoned[bounds.unaligned_poison_index] = poison;
    CHECK(run_scan(unaligned_poisoned, 1U) == bounds.expected_mask);
  }
}

TEST_CASE("Should detect non-finite BF16 values without mutating storage when "
          "vector lanes, scalar tails, or unaligned pointers are scanned") {
  // Given: finite BF16 edge codes (subnormals, -0.0, +/-max finite) and all
  // four non-finite classes (+Inf, -Inf, qNaN, sNaN) across lengths 1..19.
  const FiniteScanSweepBounds bounds{
      .max_length = 19U,
      .unaligned_poison_index = 10U,
      .expected_mask = backend::detail::status_mask(
          backend::detail::NonFiniteDeviceStatusBit::input_nonfinite),
  };

  // When: aligned lengths 1..19 (vector + every tail length 0..7) and an
  // unaligned pointer (+1 element = 2-byte offset) are scanned cleanly and
  // with injected non-finite values at every lane and tail position.
  // Then: every non-finite class triggers input_nonfinite at every lane 0..7,
  // in the scalar tail, and on the unaligned scalar fallback.
  verify_finite_scan_cases<std::uint16_t>(bounds, run_bf16_finite_scan);
}

TEST_CASE("Should detect non-finite FP32 values when vector lanes, scalar "
          "tails, or unaligned pointers are scanned") {
  // Given: finite FP32 edge words (subnormals, -0.0, +/-max finite) and all
  // four non-finite classes (+Inf, -Inf, qNaN, sNaN) across lengths 1..11.
  const FiniteScanSweepBounds bounds{
      .max_length = 11U,
      .unaligned_poison_index = 6U,
      .expected_mask =
          backend::detail::status_mask(
              backend::detail::NonFiniteDeviceStatusBit::input_nonfinite) |
          backend::detail::status_mask(
              backend::detail::NonFiniteDeviceStatusBit::
                  dtype_conversion_nonfinite),
  };

  // When: aligned lengths 1..11 and an unaligned (+1 float = 4-byte offset)
  // slice are scanned cleanly and with each non-finite class at every slot.
  // Then: every non-finite class triggers both status bits across vector lanes,
  // scalar tails, and unaligned fallback.
  verify_finite_scan_cases<std::uint32_t>(bounds, run_fp32_finite_scan);
}

} // namespace
