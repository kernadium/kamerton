#pragma once

#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../../test/doctest/error_support.hpp"
#include "../../source/optimizer/device_port.hpp"
#include "../backend/kokkos_device_test_support.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/kokkos/configuration/model_configuration.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/kokkos/optimizer/state.hpp"
#include "kamerton/kokkos/optimizer/step.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "transaction_test_support.hpp"

namespace kamerton::kokkos::optimizer::test_support {

using TensorMap = std::map<std::string, std::vector<float>>;

[[nodiscard]] inline configuration::ModelConfiguration unit_model() {
  return configuration::ModelConfiguration(2, 2, 3, 1, 2, true, 1.0e-6);
}

[[nodiscard]] inline configuration::OptimizerConfiguration
adamw32_configuration() {
  return configuration::OptimizerConfiguration(
      configuration::OptimizerVariant::adamw32, 0.01, 0.9, 0.999, 1.0e-8, 0.1);
}

template <std::size_t Rank>
[[nodiscard]] inline backend::DeviceTensorView
view(const backend::DeviceFloatStorage &storage,
     const std::array<std::uint64_t, Rank> &dimensions) {
  return backend::DeviceTensorView(
      storage,
      backend::test_support::contiguous_descriptor(storage, dimensions));
}

[[nodiscard]] inline std::vector<float>
download(const backend::DeviceTensorView &source) {
  return backend::test_support::download_raw(source.storage());
}

[[nodiscard]] inline std::vector<std::byte>
download_bytes(const OptimizerTensorView &source) {
  return detail::download_explicit_state_view(
      source, source.descriptor().shape().checked_element_count(),
      detail::StateTransferPurpose::diagnostic);
}

[[nodiscard]] inline std::vector<float>
download(const OptimizerTensorView &source) {
  const std::uint64_t element_count =
      source.descriptor().shape().checked_element_count();
  const std::vector<std::byte> payload = detail::download_explicit_state_view(
      source, element_count * sizeof(float),
      detail::StateTransferPurpose::diagnostic);
  return kamerton::tensorpack::serialization::decode_little_endian_elements<
      float>(payload);
}

[[nodiscard]] inline std::string sha256(std::span<const std::byte> payload) {
  return ::kamerton::cryptography::sha256_hex(payload);
}

template <typename View>
[[nodiscard]] inline std::string float_payload_sha256(const View &source) {
  const std::vector<float> values = download(source);
  ::kamerton::cryptography::Sha256 digest;
  ::kamerton::cryptography::update_binary32_values(digest, values);
  return digest.finalize_hex();
}

template <typename Error, typename Operation, typename Code>
inline void require_error_code(Operation &&operation, Code expected,
                               const char *failure_message) {
  ::kamerton::test::require_doctest_error_code<Error>(
      std::forward<Operation>(operation), expected, failure_message);
}

template <typename Operation>
inline void require_optimizer_error(Operation &&operation,
                                    OptimizerErrorCode expected) {
  ::kamerton::test::require_doctest_error_code<OptimizerError>(
      std::forward<Operation>(operation), expected,
      "cpp_kokkos optimizer did not return the expected typed refusal",
      [expected](const OptimizerError &error) {
        CAPTURE(identifier(expected));
        CAPTURE(identifier(error.code()));
      });
}

template <typename Operation>
inline void require_engine_error(Operation &&operation,
                                 engine::EngineErrorCode expected) {
  ::kamerton::test::require_doctest_error_code<engine::EngineError>(
      std::forward<Operation>(operation), expected,
      "cpp_kokkos engine did not return the expected typed refusal");
}

struct TrainingBatch final {
  backend::DeviceFloatStorage input;
  backend::DeviceFloatStorage target;
};

[[nodiscard]] inline TrainingBatch
default_training_batch(std::string_view prefix) {
  return TrainingBatch{backend::test_support::upload(
                           std::array<float, 4U>{0.25F, -0.5F, 0.75F, 0.125F},
                           std::string(prefix) + "_input"),
                       backend::test_support::upload(
                           std::array<float, 4U>{0.5F, -0.25F, -0.125F, 0.375F},
                           std::string(prefix) + "_target")};
}

[[nodiscard]] inline const OptimizerParameterState &
require_parameter_state(const OptimizerState &state,
                        std::string_view canonical_name) {
  const auto found = std::ranges::find_if(
      state.parameter_states(), [&](const auto &parameter_state) {
        return parameter_state.canonical_name() == canonical_name;
      });
  REQUIRE(found != state.parameter_states().end());
  return *found;
}

[[nodiscard]] inline TensorMap
parameter_values(const engine::ParameterRegistry &registry) {
  TensorMap values;
  for (const engine::ParameterRegistryEntry &entry : registry.entries()) {
    values.emplace(entry.canonical_name(), download(entry.view()));
  }
  return values;
}

[[nodiscard]] inline TensorMap
gradient_values(const engine::GradientRegistry &registry) {
  TensorMap values;
  for (const engine::GradientRegistryEntry &entry : registry.entries()) {
    values.emplace(entry.canonical_name(), download(entry.view()));
  }
  return values;
}

[[nodiscard]] inline std::vector<const float *>
parameter_addresses(const engine::ParameterRegistry &registry) {
  std::vector<const float *> addresses;
  addresses.reserve(registry.entries().size());
  for (const engine::ParameterRegistryEntry &entry : registry.entries()) {
    addresses.push_back(entry.view().storage().data());
  }
  return addresses;
}

inline void
append_moment_identities(const OptimizerMomentStorage &storage,
                         std::vector<contracts::StorageIdentity> &identities) {
  if (const auto *fp32_view = std::get_if<OptimizerTensorView>(&storage)) {
    identities.push_back(fp32_view->descriptor().storage_identity());
    return;
  }
  const auto &q8 = std::get<Q8MomentStorage>(storage);
  identities.push_back(q8.moment_code().descriptor().storage_identity());
  identities.push_back(q8.moment_scale().descriptor().storage_identity());
}

[[nodiscard]] inline std::vector<contracts::StorageIdentity>
moment_addresses(const OptimizerState &state) {
  std::vector<contracts::StorageIdentity> addresses;
  addresses.reserve(state.parameter_states().size() * 4U);
  for (const OptimizerParameterState &parameter : state.parameter_states()) {
    append_moment_identities(parameter.first_moment_storage(), addresses);
    append_moment_identities(parameter.second_moment_storage(), addresses);
  }
  return addresses;
}

[[nodiscard]] inline std::vector<contracts::StorageIdentity>
state_storage_identities(const OptimizerState &state) {
  std::vector<contracts::StorageIdentity> identities = moment_addresses(state);
  identities.push_back(
      state.cohort_ages().first_beta_product().descriptor().storage_identity());
  identities.push_back(state.cohort_ages()
                           .second_beta_product()
                           .descriptor()
                           .storage_identity());
  return identities;
}

struct LiveOwnershipSnapshot final {
  std::string generation;
  std::vector<const float *> parameters;
  std::vector<contracts::StorageIdentity> moments;
  contracts::training::OptimizerStateIdentity state_identity;
  std::uint64_t update_count;
};

[[nodiscard]] inline LiveOwnershipSnapshot
capture_live_ownership(const engine::InitializedEngine &initialized,
                       const OptimizerState &state) {
  return LiveOwnershipSnapshot{
      initialized.parameter_generation_identity().value(),
      parameter_addresses(initialized.parameter_registry()),
      moment_addresses(state), state.state_identity(),
      state.cohort_ages().update_count()};
}

inline void
require_live_ownership_unchanged(const engine::InitializedEngine &initialized,
                                 const OptimizerState &state,
                                 const LiveOwnershipSnapshot &snapshot) {
  CHECK(initialized.parameter_generation_identity().value() ==
        snapshot.generation);
  CHECK(parameter_addresses(initialized.parameter_registry()) ==
        snapshot.parameters);
  CHECK(moment_addresses(state) == snapshot.moments);
  CHECK(state.state_identity() == snapshot.state_identity);
  CHECK(state.cohort_ages().update_count() == snapshot.update_count);
}

template <typename Identity>
inline void require_all_rotated(std::span<const Identity> current,
                                std::span<const Identity> previous) {
  REQUIRE(current.size() == previous.size());
  for (std::size_t index = 0U; index < current.size(); ++index) {
    CHECK(current[index] != previous[index]);
  }
}

inline void
require_live_ownership_rotated(const LiveOwnershipSnapshot &snapshot,
                               const engine::ParameterRegistry &parameters,
                               const OptimizerState &state) {
  require_all_rotated<const float *>(parameter_addresses(parameters),
                                     snapshot.parameters);
  require_all_rotated<contracts::StorageIdentity>(moment_addresses(state),
                                                  snapshot.moments);
}

struct ScalarAdamStep final {
  float parameter;
  float first_moment;
  float second_moment;
  float first_product;
  float second_product;
};

[[nodiscard]] inline ScalarAdamStep adamw_scalar_update(
    float parameter, float gradient, float first_moment, float second_moment,
    float first_product, float second_product,
    const configuration::OptimizerConfiguration &optimizer, bool decay) {
  const float next_first_product = first_product * optimizer.beta_one();
  const float next_second_product = second_product * optimizer.beta_two();
  const float next_first = (optimizer.beta_one() * first_moment) +
                           ((1.0F - optimizer.beta_one()) * gradient);
  const float next_second =
      (optimizer.beta_two() * second_moment) +
      ((1.0F - optimizer.beta_two()) * gradient * gradient);
  const float corrected_first = next_first / (1.0F - next_first_product);
  const float corrected_second = next_second / (1.0F - next_second_product);
  const float direction = corrected_first / (std::sqrt(corrected_second) +
                                             optimizer.optimizer_epsilon());
  const float decay_multiplier =
      decay ? 1.0F - (optimizer.learning_rate() * optimizer.weight_decay())
            : 1.0F;
  return ScalarAdamStep{
      (parameter * decay_multiplier) - (optimizer.learning_rate() * direction),
      next_first, next_second, next_first_product, next_second_product};
}

inline void require_close(float actual, float expected) {
  CHECK(static_cast<double>(actual) ==
        doctest::Approx(static_cast<double>(expected))
            .epsilon(3.0e-5)
            .scale(1.0e-7));
}

inline void require_close(std::span<const float> actual,
                          std::span<const float> expected) {
  REQUIRE(actual.size() == expected.size());
  for (std::size_t index = 0U; index < actual.size(); ++index) {
    CAPTURE(index);
    require_close(actual[index], expected[index]);
  }
}

inline void require_transfer_counts(std::uint64_t expected_downloads,
                                    std::uint64_t expected_uploads) {
  const detail::DevicePortTransferCounts transfers =
      detail::device_port_transfer_counts_for_testing();
  CHECK(transfers.explicit_downloads == expected_downloads);
  CHECK(transfers.explicit_uploads == expected_uploads);
}

} // namespace kamerton::kokkos::optimizer::test_support
