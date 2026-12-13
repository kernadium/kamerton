
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../device_port.hpp"
#include "kamerton/kokkos/tensorpack/tensorpack.hpp"
#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "kamerton/optimizer/representation/optimizer_layout.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "persistence_internal.hpp"

namespace kamerton::kokkos::optimizer::inline checkpoint_internal {
namespace {
[[nodiscard]] std::vector<std::byte>
download_checkpoint(const OptimizerTensorView &view, Binary32StateRole role) {
  const std::uint64_t bytes = binary32_byte_count(view.descriptor().shape());
  std::vector<std::byte> payload = detail::download_explicit_state_view(
      view, bytes, detail::StateTransferPurpose::checkpoint);
  require_valid_binary32(payload, role);
  return payload;
}

[[nodiscard]] std::vector<std::byte>
download_unsigned8_checkpoint(const OptimizerTensorView &view) {
  if (view.descriptor().element_data_type() !=
      contracts::ElementDataType::unsigned8) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "q8 moment code dtype changed");
  }
  return detail::download_explicit_state_view(
      view, unsigned8_byte_count(view.descriptor().shape()),
      detail::StateTransferPurpose::checkpoint);
}
} // namespace
[[nodiscard]] std::vector<shared_tensorpack::TensorRecord>
records_from_state(const OptimizerState &state) {
  std::vector<shared_tensorpack::TensorRecord> records;
  if (state.parameter_states().size() >
      (std::numeric_limits<std::size_t>::max() - 3U) / 4U) {
    throw OptimizerError(OptimizerErrorCode::extent_unrepresentable,
                         "optimizer-state record count overflowed");
  }
  records.reserve((state.parameter_states().size() * 4U) + 3U);
  for (const OptimizerParameterState &parameter : state.parameter_states()) {
    if (!parameter.uses_blockwise_q8()) {
      records.emplace_back(
          moment_name(parameter.canonical_name(), OptimizerMomentKind::first),
          dtypes::ElementDataType::binary32, dimensions(parameter.shape()),
          download_checkpoint(parameter.first_moment(),
                              Binary32StateRole::first_moment));
      records.emplace_back(
          moment_name(parameter.canonical_name(), OptimizerMomentKind::second),
          dtypes::ElementDataType::binary32, dimensions(parameter.shape()),
          download_checkpoint(parameter.second_moment(),
                              Binary32StateRole::second_moment));
      continue;
    }
    const auto append_q8 = [&](OptimizerMomentKind kind,
                               const Q8MomentStorage &storage) {
      const std::string code_name = q8_moment_name(
          parameter.canonical_name(), kind, Q8MomentComponent::code);
      const std::string scale_name = q8_moment_name(
          parameter.canonical_name(), kind, Q8MomentComponent::scale);
      std::vector<std::byte> codes =
          download_unsigned8_checkpoint(storage.moment_code());
      std::vector<std::byte> scales = download_checkpoint(
          storage.moment_scale(), Binary32StateRole::q8_scale);
      require_valid_q8(codes, scales, kind,
                       parameter.shape().checked_element_count());
      records.emplace_back(code_name, dtypes::ElementDataType::unsigned8,
                           dimensions(parameter.shape()), std::move(codes));
      records.emplace_back(scale_name, dtypes::ElementDataType::binary32,
                           std::vector<std::uint64_t>{storage.block_count()},
                           std::move(scales));
    };
    append_q8(OptimizerMomentKind::first,
              std::get<Q8MomentStorage>(parameter.first_moment_storage()));
    append_q8(OptimizerMomentKind::second,
              std::get<Q8MomentStorage>(parameter.second_moment_storage()));
  }
  const ::kamerton::configuration::TensorShape &cohort_shape =
      state.cohort_ages().first_beta_product().descriptor().shape();
  const auto append_cohort_record = [&](const std::string_view name,
                                        const auto &product) {
    records.emplace_back(
        std::string(name), dtypes::ElementDataType::binary32,
        dimensions(cohort_shape),
        download_checkpoint(product, Binary32StateRole::cohort_product));
  };
  append_cohort_record(first_product_name,
                       state.cohort_ages().first_beta_product());
  append_cohort_record(second_product_name,
                       state.cohort_ages().second_beta_product());
  const std::uint64_t update_count = state.cohort_ages().update_count();
  std::vector<std::byte> update_payload =
      ::kamerton::tensorpack::serialization::encode_little_endian_u64(
          update_count);
  records.emplace_back(std::string(update_count_name),
                       dtypes::ElementDataType::unsigned64,
                       std::vector<std::uint64_t>{}, std::move(update_payload));
  return records;
}
[[nodiscard]] shared_tensorpack::ResourceBudget
resource_budget(const configuration::ModelConfiguration &model,
                const configuration::OptimizerConfiguration &optimizer) {
  try {
    return ::kamerton::optimizer::representation::
        optimizer_state_resource_budget(model, optimizer);
  } catch (const ::kamerton::optimizer::representation::ArtifactError &error) {
    throw OptimizerError(OptimizerErrorCode::extent_unrepresentable,
                         error.what());
  }
}
} // namespace kamerton::kokkos::optimizer::inline checkpoint_internal
