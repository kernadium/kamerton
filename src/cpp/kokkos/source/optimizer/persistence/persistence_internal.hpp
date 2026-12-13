#pragma once

#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "kamerton/configuration/optimizer_state_compatibility.hpp"
#include "kamerton/kokkos/configuration/configuration.hpp"
#include "kamerton/kokkos/optimizer/persistence.hpp"
#include "kamerton/kokkos/tensorpack/tensorpack.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::kokkos::optimizer::detail {

// A model-derived read bound, available before resident optimizer allocation.
[[nodiscard]] tensorpack::ResourceBudget optimizer_state_resource_budget(
    const configuration::AdmittedConfiguration &configuration);

} // namespace kamerton::kokkos::optimizer::detail

namespace kamerton::kokkos::optimizer::inline checkpoint_internal {

namespace shared_tensorpack = ::kamerton::kokkos::tensorpack;
namespace wire = ::kamerton::tensorpack::serialization;
namespace record = ::kamerton::configuration;

inline constexpr std::string_view first_product_name =
    "optimizer_state.first_beta_product";
inline constexpr std::string_view second_product_name =
    "optimizer_state.second_beta_product";
inline constexpr std::string_view update_count_name =
    "optimizer_state.update_count";

enum class Binary32StateRole : std::uint8_t {
  first_moment,
  second_moment,
  cohort_product,
  q8_scale,
};

enum class Q8MomentComponent : std::uint8_t {
  code,
  scale,
};

[[nodiscard]] const configuration::OptimizerConfiguration &
require_optimizer(const configuration::AdmittedConfiguration &configuration);
[[nodiscard]] std::uint64_t
binary32_byte_count(const ::kamerton::configuration::TensorShape &shape);
[[nodiscard]] std::uint64_t
unsigned8_byte_count(const ::kamerton::configuration::TensorShape &shape);
[[nodiscard]] std::vector<std::uint64_t>
dimensions(const ::kamerton::configuration::TensorShape &shape);
[[nodiscard]] std::string moment_name(std::string_view parameter_name,
                                      OptimizerMomentKind moment);
[[nodiscard]] std::string q8_moment_name(std::string_view parameter_name,
                                         OptimizerMomentKind moment,
                                         Q8MomentComponent component);
void require_valid_binary32(std::span<const std::byte> payload,
                            Binary32StateRole role);
void require_valid_q8(std::span<const std::byte> codes,
                      std::span<const std::byte> scales,
                      OptimizerMomentKind kind, std::uint64_t element_count);
void require_record(const shared_tensorpack::TensorRecord *record,
                    dtypes::ElementDataType data_type,
                    std::span<const std::uint64_t> shape);
[[nodiscard]] std::uint64_t
read_update_count(const shared_tensorpack::TensorPack &pack);
[[nodiscard]] std::vector<shared_tensorpack::TensorRecord>
records_from_state(const OptimizerState &state);
[[nodiscard]] shared_tensorpack::ResourceBudget
resource_budget(const configuration::ModelConfiguration &model,
                const configuration::OptimizerConfiguration &optimizer);
[[nodiscard]] OptimizerState
execute_load(const configuration::AdmittedConfiguration &configuration,
             const engine::ParameterRegistry &parameters,
             std::span<const std::byte> bytes,
             const OptimizerStateArtifact &artifact);

template <typename Operation>
decltype(auto) checkpoint_persistence_boundary(std::string_view context_prefix,
                                               Operation operation) {
  try {
    return operation();
  } catch (const OptimizerError &) {
    throw;
  } catch (const record::ConfigurationError &error) {
    throw OptimizerError(OptimizerErrorCode::artifact_mismatch, error.what());
  } catch (const shared_tensorpack::TensorPackFormatError &error) {
    throw OptimizerError(OptimizerErrorCode::tensorpack_refused, error.what());
  } catch (const std::bad_alloc &) {
    throw OptimizerError(OptimizerErrorCode::allocation_failed,
                         std::string(context_prefix) + " allocation failed");
  } catch (const std::length_error &) {
    throw OptimizerError(OptimizerErrorCode::extent_unrepresentable,
                         std::string(context_prefix) +
                             " extent is unrepresentable");
  }
}

} // namespace kamerton::kokkos::optimizer::inline checkpoint_internal
