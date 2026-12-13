#pragma once

#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../../test/doctest/error_support.hpp"
#include "../../../test/test_expect_support.hpp"
#include "../backend/kokkos_device_test_support.hpp"
#include "kamerton/contracts/element_data_type.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"
#include "kamerton/kokkos/configuration/model_configuration.hpp"
#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/kokkos/tensorpack/tensorpack.hpp"

namespace kamerton::kokkos::engine::test_support {

inline constexpr tensorpack::ResourceBudget broad_budget{
    .maximum_file_bytes = 1U << 20U,
    .maximum_tensor_count = 64U,
    .maximum_total_payload_bytes = 1U << 18U,
};

[[nodiscard]] inline configuration::ModelConfiguration
unit_model(bool output_bias = true) {
  return configuration::ModelConfiguration(1, 1, 1, 1, 1, output_bias, 1.0e-6);
}

template <backend::DeviceComputeElement Element>
[[nodiscard]] inline std::vector<Element>
download_view(const backend::BasicDeviceTensorView<Element> &source) {
  return backend::test_support::download_raw(source.storage());
}

[[nodiscard]] inline std::vector<float>
download_view(const engine::GraphOutputView &source) {
  return download_view(std::get<backend::DeviceTensorView>(source));
}

[[nodiscard]] inline float
scalar_fp32_value(const backend::DeviceTensorView &source) {
  const auto values = download_view(source);
  REQUIRE(values.size() == 1U);
  return values.front();
}

[[nodiscard]] inline std::uint16_t
scalar_bf16_value(const engine::GraphOutputView &source) {
  REQUIRE(std::holds_alternative<backend::DeviceBFloat16TensorView>(source));
  const auto &typed = std::get<backend::DeviceBFloat16TensorView>(source);
  CHECK(typed.descriptor().element_data_type() ==
        contracts::ElementDataType::bfloat16);
  const auto values = download_view(typed);
  REQUIRE(values.size() == 1U);
  return std::bit_cast<std::uint16_t>(values.front());
}

template <typename Operation>
inline void require_engine_error(
    Operation &&operation, engine::EngineErrorCode expected,
    std::string_view message =
        "Kokkos engine did not return the expected typed refusal") {
  ::kamerton::test::require_doctest_error_code<engine::EngineError>(
      std::forward<Operation>(operation), expected, message,
      [expected](const engine::EngineError &error) {
        CAPTURE(engine::identifier(expected));
        CAPTURE(engine::identifier(error.code()));
      });
}

inline void require_backward_refusal(
    engine::InitializedEngine &owner,
    const engine::GraphForwardResult &forward_result,
    const engine::GraphTarget &target, std::string batch_id,
    engine::EngineErrorCode expected =
        engine::EngineErrorCode::stale_or_missing_activation_cache) {
  require_engine_error(
      [&] {
        static_cast<void>(engine::backward(owner, forward_result, target,
                                           std::move(batch_id)));
      },
      expected);
}

[[nodiscard]] inline engine::GraphTarget
scalar_target(const backend::DeviceFloatStorage &storage) {
  return engine::GraphTarget(
      backend::test_support::matrix_view(storage, 1U, 1U));
}

inline void
require_fresh_result_outputs(std::span<const float *const> first_outputs,
                             std::span<const float *const> second_outputs,
                             std::span<const float *const> sources) {
  REQUIRE(first_outputs.size() == second_outputs.size());
  for (std::size_t output = 0U; output < first_outputs.size(); ++output) {
    for (const float *source_pointer : sources) {
      CHECK(first_outputs[output] != source_pointer);
      CHECK(second_outputs[output] != source_pointer);
    }
    for (const float *second_pointer : second_outputs) {
      CHECK(first_outputs[output] != second_pointer);
    }
    for (std::size_t other = output + 1U; other < first_outputs.size();
         ++other) {
      CHECK(first_outputs[output] != first_outputs[other]);
      CHECK(second_outputs[output] != second_outputs[other]);
    }
  }
}

using ::kamerton::test::binary32_payload;

[[nodiscard]] inline std::vector<tensorpack::TensorRecord>
records_of(const tensorpack::TensorPack &pack) {
  return std::vector<tensorpack::TensorRecord>(pack.records().begin(),
                                               pack.records().end());
}

[[nodiscard]] inline std::size_t
record_index(std::span<const tensorpack::TensorRecord> values,
             std::string_view canonical_name) {
  const auto found = std::ranges::find(values, canonical_name,
                                       &tensorpack::TensorRecord::name);
  REQUIRE(found != values.end());
  return static_cast<std::size_t>(found - values.begin());
}

[[nodiscard]] inline std::vector<std::byte>
encode_pack(std::span<const tensorpack::TensorRecord> values,
            const tensorpack::ResourceBudget &budget = broad_budget) {
  return tensorpack::write_tensor_pack(values, budget);
}

template <typename Dump>
[[nodiscard]] inline tensorpack::TensorPack
read_pack_from_dump(const Dump &dump,
                    const tensorpack::ResourceBudget &budget = broad_budget) {
  return tensorpack::read_tensor_pack(dump.bytes(), dump.artifact().sha256(),
                                      budget);
}

[[nodiscard]] inline engine::ParameterGenerationIdentity
generation_for(const configuration::ModelConfiguration &configured_model,
               const tensorpack::TensorPack &pack) {
  constexpr std::array<std::byte, 1U> separator{std::byte{0}};
  cryptography::Sha256 digest;
  for (const configuration::ParameterShapeDescriptor descriptor :
       configuration::plan_parameter_shapes(configured_model)) {
    const tensorpack::TensorRecord *record =
        pack.find(descriptor.name().canonical_name());
    REQUIRE(record != nullptr);
    cryptography::update_fingerprint_text(digest, record->name());
    digest.update(separator);
    cryptography::update_decimal_dimensions(digest, record->shape());
    digest.update(separator);
    digest.update(record->payload());
  }
  return engine::ParameterGenerationIdentity(digest.finalize_hex());
}

[[nodiscard]] inline engine::EngineStateArtifact
artifact_for(std::span<const std::byte> bytes,
             const engine::ParameterGenerationIdentity &generation,
             const configuration::ModelConfiguration &configured_model) {
  return engine::EngineStateArtifact(
      static_cast<std::uint64_t>(bytes.size()),
      tensorpack::hash_tensor_pack(bytes),
      engine::ParameterGenerationIdentity(generation.value()),
      generation.value(), configured_model);
}

[[nodiscard]] inline std::vector<backend::ConstDeviceFloatStorage>
retain_parameter_allocations(const engine::InitializedEngine &initialized) {
  std::vector<backend::ConstDeviceFloatStorage> retained;
  retained.reserve(initialized.parameter_registry().entries().size());
  for (const engine::ParameterRegistryEntry &entry :
       initialized.parameter_registry().entries()) {
    retained.push_back(entry.view().storage());
  }
  return retained;
}

inline void require_same_allocations(
    const engine::InitializedEngine &initialized,
    std::span<const backend::ConstDeviceFloatStorage> expected) {
  REQUIRE(initialized.parameter_registry().entries().size() == expected.size());
  for (std::size_t index = 0U; index < expected.size(); ++index) {
    CHECK(initialized.parameter_registry()
              .entries()[index]
              .view()
              .storage()
              .data() == expected[index].data());
  }
}

template <backend::DeviceComputeElement Element>
using UploadedTensor = backend::test_support::UploadedView<Element>;

using backend::test_support::uploaded_matrix;
using backend::test_support::uploaded_vector;

template <std::size_t Rank>
[[nodiscard]] inline UploadedTensor<float> uploaded_with_layout(
    std::span<const float> values, std::array<std::uint64_t, Rank> dimensions,
    std::array<std::uint64_t, Rank> strides, std::uint64_t offset,
    std::array<std::uint8_t, Rank> axes,
    contracts::NormalizedLayoutTransform transform, std::string_view label) {
  return UploadedTensor<float>(
      values, label,
      [](const auto &source, std::string_view name) {
        return backend::test_support::upload(source, name);
      },
      [&](const auto &storage) {
        return backend::DeviceTensorView(
            storage, backend::test_support::descriptor(storage, dimensions,
                                                       strides, offset, axes,
                                                       std::move(transform)));
      });
}

[[nodiscard]] inline UploadedTensor<float> uploaded_matrix_with_layout(
    std::span<const float> values, std::uint64_t rows, std::uint64_t columns,
    std::array<std::uint64_t, 2U> strides, std::uint64_t offset,
    std::array<std::uint8_t, 2U> axes,
    contracts::NormalizedLayoutTransform transform, std::string_view label) {
  return uploaded_with_layout<2U>(values, {rows, columns}, strides, offset,
                                  axes, std::move(transform), label);
}

[[nodiscard]] inline UploadedTensor<float>
uploaded_offset_matrix(std::span<const float> values, std::uint64_t rows,
                       std::uint64_t columns, std::string_view label,
                       std::uint64_t offset = 1U) {
  return uploaded_matrix_with_layout(
      values, rows, columns, {columns, 1U}, offset, {0U, 1U},
      contracts::NormalizedLayoutTransform::identity(2U), label);
}

[[nodiscard]] inline UploadedTensor<float> uploaded_strided_matrix(
    std::span<const float> values, std::uint64_t rows, std::uint64_t columns,
    std::array<std::uint64_t, 2U> strides, std::uint64_t offset,
    std::array<std::uint64_t, 2U> transform_steps, std::string_view label) {
  const std::array<std::uint8_t, 2U> identity_axes{0U, 1U};
  return uploaded_matrix_with_layout(
      values, rows, columns, strides, offset, identity_axes,
      contracts::NormalizedLayoutTransform(identity_axes, transform_steps),
      label);
}

[[nodiscard]] inline UploadedTensor<float>
uploaded_transposed_matrix(std::span<const float> values, std::uint64_t rows,
                           std::uint64_t columns, std::string_view label) {
  const std::array<std::uint8_t, 2U> transposed_axes{1U, 0U};
  const std::array<std::uint64_t, 2U> unit_steps{1U, 1U};
  return uploaded_matrix_with_layout(
      values, rows, columns, {1U, rows}, 0U, transposed_axes,
      contracts::NormalizedLayoutTransform(transposed_axes, unit_steps), label);
}

[[nodiscard]] inline UploadedTensor<float>
uploaded_strided_vector(std::span<const float> values, std::uint64_t length,
                        std::uint64_t step, std::string_view label) {
  const std::array<std::uint8_t, 1U> axis{0U};
  const std::array<std::uint64_t, 1U> steps{step};
  return uploaded_with_layout<1U>(
      values, {length}, {step}, 0U, axis,
      contracts::NormalizedLayoutTransform(axis, steps), label);
}

[[nodiscard]] inline tensorpack::TensorPack
read_encoded_pack(std::span<const tensorpack::TensorRecord> values,
                  const tensorpack::ResourceBudget &budget = broad_budget) {
  const auto encoded = encode_pack(values, budget);
  return tensorpack::read_tensor_pack(
      encoded, tensorpack::hash_tensor_pack(encoded), budget);
}

inline void
require_exact_device_values(const backend::DeviceFloatStorage &storage,
                            std::span<const float> expected) {
  backend::test_support::require_exact_values(
      backend::test_support::download(storage), expected);
}

inline void require_matmul_route(const backend::DeviceRouteEvidence &route) {
  backend::test_support::require_library_route(
      route, "kokkos_kernels_gemm_fp32",
      "library_fp32_summation_in_library_order");
}

template <typename Result>
inline void require_matmul_evidence(const Result &result,
                                    contracts::TensorViewClass left,
                                    contracts::TensorViewClass right) {
  CHECK(result.left_view_class() == left);
  CHECK(result.right_view_class() == right);
  require_matmul_route(result.route());
}

} // namespace kamerton::kokkos::engine::test_support
