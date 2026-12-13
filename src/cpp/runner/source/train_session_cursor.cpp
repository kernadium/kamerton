#include "kamerton/runner/train_session_cursor.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <span>
#include <string_view>

#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/configuration/tensor_shape.hpp"
#include "kamerton/contracts/protocol/error.hpp"
#include "kamerton/contracts/protocol/train_sequence.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::runner {
namespace {
namespace protocol = contracts::protocol;

[[noreturn]] void fail(RunnerErrorCode code, std::string_view message) {
  throw RunnerError(code, message);
}

[[nodiscard]] std::uint64_t parse_declared_byte_count(std::string_view text) {
  std::uint64_t value = 0U;
  const auto [end, ec] = std::from_chars(text.begin(), text.end(), value);
  if (ec != std::errc{} || end != text.end()) {
    throw tensorpack::serialization::TensorPackFormatError(
        "declared artifact byte_count overflows UINT64");
  }
  return value;
}

} // namespace

void require_train_sequence_control_session(TrainInvocationMode mode) {
  if (mode != TrainInvocationMode::session) {
    fail(RunnerErrorCode::invalid_operation_shape,
         "train_sequence_control is permitted only in ordinary train sessions");
  }
}

std::uint32_t
admit_train_sequence_pairs(const protocol::RunnerRequest &request) {
  try {
    return protocol::train_sequence_pair_count(request);
  } catch (const protocol::ProtocolError &error) {
    fail(RunnerErrorCode::invalid_operation_shape, error.what());
  }
}

std::uint32_t detail::admit_cyclic_train_step_count(
    std::uint32_t pair_count, std::span<const std::byte> control_bytes) {
  try {
    return protocol::train_sequence_step_count(pair_count, control_bytes);
  } catch (const protocol::ProtocolError &error) {
    fail(RunnerErrorCode::invalid_operation_shape, error.what());
  }
}

std::uint64_t
cyclic_train_input_byte_sum(const protocol::RunnerRequest &request,
                            const configuration::AdmittedConfiguration &config,
                            CyclicTrainByteInputs inputs) {
  namespace pack = tensorpack::serialization;
  static_assert(sizeof(float) == sizeof(std::uint32_t));
  if (!config.workload_configuration().has_value()) {
    fail(RunnerErrorCode::invalid_operation_shape,
         "train requires a loss and an optimizer");
  }
  const auto &workload = *config.workload_configuration();
  const auto &model = config.model_configuration();
  const auto input_elements =
      artifacts::graph_source_tensor_shape(workload, model, "input")
          .checked_element_count();
  const auto target_elements =
      artifacts::graph_source_tensor_shape(workload, model, "target")
          .checked_element_count();
  const auto decoded_one_pair =
      pack::checked_add(pack::checked_multiply(input_elements, sizeof(float)),
                        pack::checked_multiply(target_elements, sizeof(float)));
  const auto decoded_pairs =
      pack::checked_multiply(inputs.pair_count, decoded_one_pair);
  std::uint64_t declared_step_bytes = 0U;
  std::uint64_t declared_all_bytes = 0U;
  for (const auto &reference : request.inputs()) {
    const auto count = parse_declared_byte_count(reference.byte_count());
    if (reference.name().starts_with("step_")) {
      declared_step_bytes = pack::checked_add(declared_step_bytes, count);
      declared_all_bytes = pack::checked_add(declared_all_bytes, count);
    } else if (reference.name() == "parameters" ||
               reference.name() == "optimizer_state_tensorpack") {
      declared_all_bytes = pack::checked_add(declared_all_bytes, count);
    }
  }
  const auto with_base =
      pack::checked_add(inputs.base_host_bytes,
                        pack::checked_add(declared_step_bytes, decoded_pairs));
  const auto with_declared =
      pack::checked_add(declared_all_bytes, decoded_pairs);
  return std::max(with_base, with_declared);
}

void require_cyclic_train_byte_bound(
    const protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &config,
    CyclicTrainByteInputs inputs, std::uint64_t maximum_bytes) {
  std::uint64_t required_bytes = 0U;
  try {
    required_bytes = cyclic_train_input_byte_sum(request, config, inputs);
  } catch (const tensorpack::serialization::TensorPackFormatError &) {
    fail(RunnerErrorCode::invalid_operation_shape,
         "ordinary cyclic train input pairs exceed the host resource bound");
  }
  if (required_bytes > maximum_bytes) {
    fail(RunnerErrorCode::invalid_operation_shape,
         "ordinary cyclic train input pairs exceed the host resource bound");
  }
}

} // namespace kamerton::runner
