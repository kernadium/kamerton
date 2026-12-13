#pragma once

#include "application/application_internal.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/graph.hpp"

namespace kamerton::kokkos::runner::detail {

inline constexpr std::string_view tensor_contract = "kamerton:tensorpack:1.0";
inline constexpr std::string_view tensor_media =
    "application/vnd.kamerton.tensorpack.v1";

[[nodiscard]] const artifacts::ArtifactPayload &
input_payload(std::span<const artifacts::ArtifactPayload> inputs,
              std::string_view name, std::string_view contract,
              std::string_view media);
[[nodiscard]] const contracts::protocol::OutputDeclaration &
output_declaration(const contracts::protocol::RunnerRequest &request,
                   std::string_view name, std::string_view contract,
                   std::string_view media);
[[nodiscard]] bool has_input(const contracts::protocol::RunnerRequest &request,
                             std::string_view name);
[[nodiscard]] bool has_output(const contracts::protocol::RunnerRequest &request,
                              std::string_view name);
void require_input_binding(const contracts::protocol::RunnerRequest &request,
                           std::span<const artifacts::ArtifactPayload> inputs);
[[nodiscard]] tensorpack::ResourceBudget
one_tensor_budget(std::string_view name,
                  const ::kamerton::configuration::TensorShape &shape);
[[nodiscard]] tensorpack::TensorRecord
read_one_tensor(const artifacts::ArtifactPayload &payload,
                const ::kamerton::configuration::TensorShape &shape,
                contracts::ElementDataType dtype,
                std::string_view record_name = {});
[[nodiscard]] backend::DeviceFloatStorage
upload_binary32(const tensorpack::TensorRecord &record);
[[nodiscard]] backend::DeviceUInt32Storage
upload_class_indices(const tensorpack::TensorRecord &record,
                     std::uint64_t class_count);
[[nodiscard]] backend::DeviceTensorView
float_view(const backend::DeviceFloatStorage &storage,
           const ::kamerton::configuration::TensorShape &shape);
[[nodiscard]] backend::DeviceUInt32TensorView
class_index_view(const backend::DeviceUInt32Storage &storage,
                 const ::kamerton::configuration::TensorShape &shape);
template <backend::DeviceComputeElement Element>
[[nodiscard]] std::vector<std::byte>
tensor_bytes(const std::string &name,
             const backend::BasicDeviceTensorView<Element> &view);
template <backend::DeviceComputeElement Element>
[[nodiscard]] tensorpack::TensorRecord
tensor_record(std::string name,
              const backend::BasicDeviceTensorView<Element> &view);
[[nodiscard]] std::vector<std::byte>
tensor_bytes(std::string name, const engine::GraphOutputView &view);
[[nodiscard]] tensorpack::TensorRecord
tensor_record(std::string name, const engine::GraphOutputView &view);

} // namespace kamerton::kokkos::runner::detail
