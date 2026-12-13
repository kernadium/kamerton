#include "artifact_io.hpp"

#include <algorithm>
#include <array>
#include <utility>

#include "../backend/device_storage/device_tensor_internal.hpp"
#include "../engine/activation_cache/activation_cache_internal.hpp"
#include "../engine/state/state_internal.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"

namespace kamerton::kokkos::runner::detail {
namespace state = engine::detail::state_internal;
namespace wire = ::kamerton::tensorpack::serialization;

const artifacts::ArtifactPayload &
// Rule: bugprone-easily-swappable-parameters
// Reason: Artifact lookup separates role from contract and media, all checked
// before adoption.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
input_payload(std::span<const artifacts::ArtifactPayload> inputs,
              std::string_view name, std::string_view contract,
              std::string_view media) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto found = std::ranges::find_if(inputs, [&](const auto &payload) {
    return payload.reference().name() == name;
  });
  if (found == inputs.end() || found->reference().contract_id() != contract ||
      found->reference().media_type() != media) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "required input artifact has the wrong role or contract");
  }
  return *found;
}

const contracts::protocol::OutputDeclaration &
// Rule: bugprone-easily-swappable-parameters
// Reason: Output lookup separates role from its exact contract and media
// checks.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
output_declaration(const contracts::protocol::RunnerRequest &request,
                   std::string_view name, std::string_view contract,
                   std::string_view media) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  const auto declarations = request.expected_outputs();
  const auto found = std::ranges::find(
      declarations, name, &contracts::protocol::OutputDeclaration::name);
  if (found == declarations.end() || found->contract_id() != contract ||
      found->media_type() != media) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "required output has the wrong role or contract");
  }
  return *found;
}

bool has_input(const contracts::protocol::RunnerRequest &request,
               std::string_view name) {
  return std::ranges::find(request.inputs(), name,
                           &contracts::protocol::ArtifactReference::name) !=
         request.inputs().end();
}

bool has_output(const contracts::protocol::RunnerRequest &request,
                std::string_view name) {
  return std::ranges::find(request.expected_outputs(), name,
                           &contracts::protocol::OutputDeclaration::name) !=
         request.expected_outputs().end();
}

void require_input_binding(const contracts::protocol::RunnerRequest &request,
                           std::span<const artifacts::ArtifactPayload> inputs) {
  if (inputs.size() != request.inputs().size()) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "input payload count differs from the admitted request");
  }
  for (std::size_t index = 0U; index < inputs.size(); ++index) {
    if (inputs[index].reference() != request.inputs()[index]) {
      throw RunnerError(RunnerErrorCode::invalid_artifact,
                        "input payload order or identity differs from request");
    }
  }
}

tensorpack::ResourceBudget
one_tensor_budget(std::string_view name,
                  const ::kamerton::configuration::TensorShape &shape) {
  return ::kamerton::tensorpack::single_tensor_pack_budget(
      name, shape, sizeof(float), state::checked_add, state::checked_multiply);
}

tensorpack::TensorRecord
read_one_tensor(const artifacts::ArtifactPayload &payload,
                const ::kamerton::configuration::TensorShape &shape,
                contracts::ElementDataType dtype,
                std::string_view record_name) {
  if (record_name.empty()) {
    record_name = payload.reference().name();
  }
  const auto pack = tensorpack::read_tensor_pack(
      payload.bytes(), payload.reference().sha256(),
      one_tensor_budget(record_name, shape));
  const auto *record = pack.find(record_name);
  if (pack.records().size() != 1U || record == nullptr ||
      record->element_data_type() != dtype ||
      !std::ranges::equal(record->shape(), shape.dimensions())) {
    throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                      "input TensorPack inventory differs from its exact role");
  }
  return *record;
}

backend::DeviceFloatStorage
upload_binary32(const tensorpack::TensorRecord &record) {
  const auto values = state::binary32_values(record);
  return backend::detail::upload_host_storage<backend::DeviceFloatStorage>(
      values, "runner." + record.name());
}

backend::DeviceUInt32Storage
upload_class_indices(const tensorpack::TensorRecord &record,
                     std::uint64_t class_count) {
  std::vector<std::uint32_t> values;
  const auto bytes = record.payload();
  std::size_t offset = 0U;
  while (offset < bytes.size()) {
    const auto value =
        wire::read_unsigned(bytes, offset, sizeof(std::uint32_t));
    if (value >= class_count) {
      throw backend::DeviceError(
          backend::DeviceErrorCode::class_index_out_of_range,
          "target class index exceeds output width");
    }
    values.push_back(static_cast<std::uint32_t>(value));
  }
  return backend::detail::upload_host_storage<backend::DeviceUInt32Storage>(
      values, "runner." + record.name());
}

namespace {

template <typename View, typename Storage>
View contiguous_device_view(const Storage &storage,
                            const ::kamerton::configuration::TensorShape &shape,
                            contracts::ElementDataType dtype) {
  return {
      storage,
      contracts::TensorViewDescriptor::contiguous(
          shape, storage.extent(0),
          contracts::StorageIdentity::for_owner(storage), dtype),
  };
}

} // namespace

backend::DeviceTensorView
float_view(const backend::DeviceFloatStorage &storage,
           const ::kamerton::configuration::TensorShape &shape) {
  return contiguous_device_view<backend::DeviceTensorView>(
      storage, shape, contracts::ElementDataType::binary32);
}

backend::DeviceUInt32TensorView
class_index_view(const backend::DeviceUInt32Storage &storage,
                 const ::kamerton::configuration::TensorShape &shape) {
  return contiguous_device_view<backend::DeviceUInt32TensorView>(
      storage, shape, contracts::ElementDataType::unsigned32);
}

template <backend::DeviceComputeElement Element>
std::vector<std::byte>
tensor_bytes(const std::string &name,
             const backend::BasicDeviceTensorView<Element> &view) {
  const auto &shape = view.descriptor().shape();
  const std::array records{tensor_record(name, view)};
  return tensorpack::write_tensor_pack(records, one_tensor_budget(name, shape));
}

template <backend::DeviceComputeElement Element>
tensorpack::TensorRecord
tensor_record(std::string name,
              const backend::BasicDeviceTensorView<Element> &view) {
  return engine::detail::capture_tensor_record(std::move(name), view);
}

std::vector<std::byte> tensor_bytes(std::string name,
                                    const engine::GraphOutputView &view) {
  return std::visit(
      [&](const auto &typed) { return tensor_bytes(std::move(name), typed); },
      view);
}

tensorpack::TensorRecord tensor_record(std::string name,
                                       const engine::GraphOutputView &view) {
  return std::visit(
      [&](const auto &typed) { return tensor_record(std::move(name), typed); },
      view);
}

template std::vector<std::byte>
tensor_bytes<float>(const std::string &, const backend::DeviceTensorView &);
template std::vector<std::byte> tensor_bytes<backend::DeviceBFloat16>(
    const std::string &, const backend::DeviceBFloat16TensorView &);
template tensorpack::TensorRecord
tensor_record<float>(std::string, const backend::DeviceTensorView &);
template tensorpack::TensorRecord tensor_record<backend::DeviceBFloat16>(
    std::string, const backend::DeviceBFloat16TensorView &);

} // namespace kamerton::kokkos::runner::detail
