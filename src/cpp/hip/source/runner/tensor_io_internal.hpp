#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "kamerton/dtypes/finite_validation.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/runner/publication.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"
#include "runner_internal.hpp"

// The wire and tensor I/O helpers of the forward and backward verbs
// (forward.cpp, backward.cpp, device_forward.cpp, device_backward.cpp). The
// templates are defined here; every other helper is defined once in
// forward.cpp. The inline namespace keeps unqualified lookup inside detail
// unchanged.

namespace kamerton::hip::runner::detail::inline tensor_io_internal {

namespace wire = ::kamerton::tensorpack::serialization;

[[nodiscard]] const configuration::WorkloadConfiguration &
workload(const configuration::AdmittedConfiguration &configuration);
[[nodiscard]] ::kamerton::configuration::TensorShape
source_shape(const configuration::AdmittedConfiguration &configuration,
             std::string_view name);
[[nodiscard]] tensorpack::ResourceBudget
one_tensor_budget(std::string_view name,
                  const ::kamerton::configuration::TensorShape &shape,
                  std::uint64_t element_bytes);
[[nodiscard]] const ::kamerton::artifacts::ArtifactPayload &
input_named(std::span<const ::kamerton::artifacts::ArtifactPayload> inputs,
            std::string_view name);
/** Join every admitted graph payload before loading its parameter owner. */
[[nodiscard]] engine::InitializedEngine load_graph_parameters(
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    std::span<const ::kamerton::artifacts::ArtifactPayload> inputs);
[[nodiscard]] std::vector<std::byte>
encode_records(std::span<const tensorpack::TensorRecord> records);

template <typename Identity>
void require_tensor_identity(const Identity &identity) {
  require_role_contract(
      identity,
      {
          .message = "forward requires the declared TensorPack contract and "
                     "media type",
      });
}

template <typename Identity>
void require_protocol_json_role(const Identity &identity,
                                std::string_view message) {
  require_role_contract(
      identity,
      {
          .contract_id =
              ::kamerton::contracts::protocol::engine_protocol_contract_id,
          .media_type = protocol_json_media_type,
          .message = message,
      });
}

template <typename Element>
[[nodiscard]] dtypes::OwnedTensor<Element>
read_tensor_record(const tensorpack::TensorRecord &record,
                   const ::kamerton::configuration::TensorShape &shape) {
  constexpr auto dtype = [] {
    if constexpr (std::is_same_v<Element, float>) {
      return dtypes::ElementDataType::binary32;
    } else if constexpr (std::is_same_v<Element, dtypes::BFloat16>) {
      return dtypes::ElementDataType::bfloat16;
    } else {
      return dtypes::ElementDataType::unsigned32;
    }
  }();
  if (record.element_data_type() != dtype ||
      !std::ranges::equal(record.shape(), shape.dimensions())) {
    usage("forward input tensor name, dtype or shape differs from the "
          "configured role");
  }
  const auto payload = record.payload();
  std::vector<Element> values;
  values.reserve(static_cast<std::size_t>(shape.checked_element_count()));
  std::size_t offset = 0U;
  while (offset < payload.size()) {
    if constexpr (std::is_same_v<Element, dtypes::BFloat16>) {
      values.push_back(dtypes::BFloat16::from_bits(static_cast<std::uint16_t>(
          wire::read_unsigned(payload, offset, 2U))));
    } else {
      const auto word =
          static_cast<std::uint32_t>(wire::read_unsigned(payload, offset, 4U));
      values.push_back(std::bit_cast<Element>(word));
    }
  }
  return dtypes::OwnedTensor<Element>(std::move(values), shape);
}

/** The one tensor of a graph source artifact. PROTOCOL-001 tensor_content
 * names the record input or target whatever the artifact role (train step
 * roles are step_NNNNNNNN_input and step_NNNNNNNN_target). */
template <typename Element>
[[nodiscard]] dtypes::OwnedTensor<Element>
read_source(const ::kamerton::artifacts::ArtifactPayload &input,
            std::string_view record_name,
            const ::kamerton::configuration::TensorShape &shape) {
  const auto &reference = input.reference();
  const auto pack = [&] {
    try {
      return tensorpack::read_tensor_pack(
          input.bytes(), reference.sha256(),
          one_tensor_budget(record_name, shape, 4U));
    } catch (const tensorpack::TensorPackFormatError &error) {
      throw engine::EngineError(engine::EngineErrorCode::tensorpack_refused,
                                error.what());
    }
  }();
  if (pack.records().size() != 1U ||
      pack.records().front().name() != record_name) {
    usage("forward input tensor inventory differs from the configured role");
  }
  return read_tensor_record<Element>(pack.records().front(), shape);
}

template <typename Element>
[[nodiscard]] tensorpack::TensorRecord
output_record(std::string_view name,
              const dtypes::OwnedTensor<Element> &tensor) {
  return tensorpack::tensor_record(std::string(name), tensor);
}

template <typename Element>
[[nodiscard]] std::vector<std::byte>
encode_output(std::string_view name,
              const dtypes::OwnedTensor<Element> &tensor) {
  const std::array records{output_record(name, tensor)};
  return encode_records(records);
}

} // namespace kamerton::hip::runner::detail::inline tensor_io_internal
