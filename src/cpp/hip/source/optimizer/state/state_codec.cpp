#include "../persistence/persistence_internal.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../device/device_port.hpp"
#include "../optimizer_internal.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::hip::optimizer {
namespace {

[[nodiscard]] std::vector<std::byte>
binary32_payload(std::span<const float> values) {
  return ::kamerton::tensorpack::serialization::encode_little_endian_binary32(
      values);
}

[[nodiscard]] std::vector<float>
binary32_values(const tensorpack::TensorRecord &record) {
  if ((record.payload().size() % sizeof(float)) != 0U) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "optimizer fp32 payload has a partial element");
  }
  return ::kamerton::tensorpack::serialization::binary32_values(
      record.payload());
}

[[nodiscard]] std::vector<std::uint64_t>
dimensions(const configuration::TensorShape &shape) {
  return std::vector<std::uint64_t>(shape.dimensions().begin(),
                                    shape.dimensions().end());
}

void append_moment_records(std::vector<tensorpack::TensorRecord> &records,
                           std::string_view parameter_name,
                           std::string_view moment_name,
                           const OptimizerMomentStorage &moment) {
  const std::string prefix =
      std::string(parameter_name) + "." + std::string(moment_name);
  if (std::holds_alternative<dtypes::OwnedTensor<float>>(moment)) {
    const auto &fp32 = std::get<dtypes::OwnedTensor<float>>(moment);
    records.emplace_back(prefix, dtypes::ElementDataType::binary32,
                         dimensions(fp32.shape()),
                         binary32_payload(fp32.values()));
    return;
  }
  const auto &q8 = std::get<Q8MomentStorage>(moment);
  const auto moment_code_bytes = std::as_bytes(q8.moment_code());
  records.emplace_back(prefix + ".moment_code",
                       dtypes::ElementDataType::unsigned8,
                       dimensions(q8.shape()),
                       std::vector<std::byte>(moment_code_bytes.begin(),
                                              moment_code_bytes.end()));
  records.emplace_back(prefix + ".moment_scale",
                       dtypes::ElementDataType::binary32,
                       std::vector<std::uint64_t>{q8.moment_scale().size()},
                       binary32_payload(q8.moment_scale()));
}

[[nodiscard]] std::vector<tensorpack::TensorRecord>
records_from_state(const OptimizerState &state) {
  std::vector<tensorpack::TensorRecord> records;
  for (const OptimizerParameterState &parameter : state.parameter_states()) {
    append_moment_records(records, parameter.canonical_name(), "first_moment",
                          parameter.first_moment());
    append_moment_records(records, parameter.canonical_name(), "second_moment",
                          parameter.second_moment());
  }
  const auto first = state.cohort_ages().first_beta_product();
  const auto second = state.cohort_ages().second_beta_product();
  records.emplace_back(
      "optimizer_state.first_beta_product", dtypes::ElementDataType::binary32,
      std::vector<std::uint64_t>{first.size()}, binary32_payload(first));
  records.emplace_back(
      "optimizer_state.second_beta_product", dtypes::ElementDataType::binary32,
      std::vector<std::uint64_t>{second.size()}, binary32_payload(second));
  const std::uint64_t count = state.cohort_ages().update_count();
  std::vector<std::byte> count_payload =
      ::kamerton::tensorpack::serialization::encode_little_endian_u64(count);
  records.emplace_back("optimizer_state.update_count",
                       dtypes::ElementDataType::unsigned64,
                       std::vector<std::uint64_t>{}, std::move(count_payload));
  return records;
}

void require_record(const tensorpack::TensorRecord *record,
                    dtypes::ElementDataType data_type,
                    std::span<const std::uint64_t> shape) {
  static_cast<void>(
      tensorpack::require_tensor_record(record, data_type, shape, [] {
        return OptimizerError(OptimizerErrorCode::invalid_state,
                              "optimizer-state record dtype or shape changed");
      }));
}

[[nodiscard]] OptimizerMomentStorage
read_moment(const tensorpack::TensorPack &pack, std::string_view parameter_name,
            std::string_view moment_name,
            const configuration::ParameterShapeDescriptor &descriptor,
            bool q8) {
  const std::string prefix =
      std::string(parameter_name) + "." + std::string(moment_name);
  if (!q8) {
    const auto *record = pack.find(prefix);
    require_record(record, dtypes::ElementDataType::binary32,
                   descriptor.shape().dimensions());
    return dtypes::OwnedTensor<float>(binary32_values(*record),
                                      descriptor.shape());
  }
  const auto *code = pack.find(prefix + ".moment_code");
  const auto *scale = pack.find(prefix + ".moment_scale");
  const std::uint64_t scale_count =
      detail::q8_block_count(descriptor.shape().checked_element_count());
  const std::array<std::uint64_t, 1U> scale_shape{scale_count};
  require_record(code, dtypes::ElementDataType::unsigned8,
                 descriptor.shape().dimensions());
  require_record(scale, dtypes::ElementDataType::binary32, scale_shape);
  std::vector<std::uint8_t> codes(code->payload().size());
  for (std::size_t index = 0U; index < codes.size(); ++index) {
    codes[index] = std::to_integer<std::uint8_t>(code->payload()[index]);
  }
  return detail::OptimizerStateAccess::q8(
      std::move(codes), binary32_values(*scale), descriptor.shape());
}

[[nodiscard]] std::vector<float>
read_products(const tensorpack::TensorPack &pack, std::string_view name,
              std::size_t count) {
  const tensorpack::TensorRecord *record = pack.find(name);
  const std::array<std::uint64_t, 1U> shape{count};
  require_record(record, dtypes::ElementDataType::binary32, shape);
  return binary32_values(*record);
}

[[nodiscard]] std::uint64_t
read_update_count(const tensorpack::TensorPack &pack) {
  const tensorpack::TensorRecord *record =
      pack.find("optimizer_state.update_count");
  require_record(record, dtypes::ElementDataType::unsigned64,
                 std::span<const std::uint64_t>{});
  return ::kamerton::tensorpack::serialization::decode_little_endian_u64(
      record->payload());
}

[[nodiscard]] OptimizerState
state_from_pack(const configuration::ModelConfiguration &model,
                const configuration::OptimizerConfiguration &optimizer,
                const engine::ParameterRegistry &parameters,
                const tensorpack::TensorPack &pack,
                const detail::OptimizerStateDescriptor &descriptor) {
  std::vector<OptimizerParameterState> states;
  states.reserve(parameters.entries().size());
  std::size_t expected_record_count = 3U;
  for (const engine::ParameterRegistryEntry &parameter : parameters.entries()) {
    const bool q8 = detail::q8_eligible(optimizer.optimizer_variant(),
                                        parameter.descriptor());
    expected_record_count += q8 ? 4U : 2U;
    states.push_back(detail::OptimizerStateAccess::parameter(
        parameter.canonical_name(),
        read_moment(pack, parameter.canonical_name(), "first_moment",
                    parameter.descriptor(), q8),
        read_moment(pack, parameter.canonical_name(), "second_moment",
                    parameter.descriptor(), q8)));
  }
  if (pack.records().size() != expected_record_count) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "optimizer-state record inventory changed");
  }
  const std::size_t count = detail::cohort_count(model);
  auto ages = detail::OptimizerStateAccess::ages(
      read_products(pack, "optimizer_state.first_beta_product", count),
      read_products(pack, "optimizer_state.second_beta_product", count),
      read_update_count(pack));
  return detail::OptimizerStateAccess::state(
      optimizer.optimizer_variant(), std::move(states), std::move(ages),
      engine::ParameterGenerationIdentity(descriptor.parameter_generation_id),
      descriptor.configuration_sha256, descriptor.compatibility);
}

} // namespace

namespace detail {

std::vector<std::byte> encode_state_tensorpack(
    const configuration::ModelConfiguration &model_configuration,
    const configuration::OptimizerConfiguration &optimizer_configuration,
    const engine::ParameterRegistry &parameter_registry,
    const OptimizerState &optimizer_state) {
  static_cast<void>(validate_state(model_configuration, optimizer_configuration,
                                   parameter_registry, optimizer_state));
  const std::vector<tensorpack::TensorRecord> records =
      records_from_state(optimizer_state);
  const auto budget =
      state_resource_budget(model_configuration, optimizer_configuration);
  std::vector<std::byte> bytes = tensorpack::write_tensor_pack(records, budget);
  if (bytes.empty() || bytes.size() > budget.maximum_file_bytes) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch,
                         "optimizer-state TensorPack exceeds its bound");
  }
  return bytes;
}

OptimizerState decode_state_tensorpack(
    const configuration::AdmittedConfiguration &configuration,
    const engine::ParameterRegistry &parameter_registry,
    std::span<const std::byte> bytes,
    const OptimizerStateDescriptor &descriptor) {
  const auto &model_configuration = configuration.model_configuration();
  const auto &optimizer_configuration = require_optimizer(configuration);
  const auto &identity = descriptor.state_tensorpack;
  const auto budget =
      state_resource_budget(model_configuration, optimizer_configuration);
  if (identity.byte_count() > budget.maximum_file_bytes ||
      identity.byte_count() != bytes.size()) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch,
                         "optimizer-state TensorPack extent changed");
  }
  const tensorpack::TensorPack pack =
      tensorpack::read_tensor_pack(bytes, identity.sha256(), budget);
  OptimizerState state =
      state_from_pack(model_configuration, optimizer_configuration,
                      parameter_registry, pack, descriptor);
  validate_compatibility(configuration, state);
  static_cast<void>(validate_state(model_configuration, optimizer_configuration,
                                   parameter_registry, state));
  return state;
}

} // namespace detail
} // namespace kamerton::hip::optimizer
