// source-exception: rules=SOURCE_MODULE_SIZE; reason=One fixture; owner=Kokkos
// One optimizer-persistence fixture joins FP32 and q8 round trips, manifest and
// physical-store corruption with explicit device-offload permission. Splitting
// this fixture would duplicate its shared setup or separate coupled authority
// and exact-store assertions.
#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <limits>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../test/current_configuration_test_support.hpp"
#include "../engine/engine_test_support.hpp"
#include "device_port.hpp"
#include "kamerton/configuration/optimizer_state_compatibility.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/kokkos/configuration/configuration.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/optimizer/persistence.hpp"
#include "kamerton/kokkos/optimizer/state.hpp"
#include "kamerton/kokkos/optimizer/step.hpp"
#include "kamerton/kokkos/tensorpack/tensorpack.hpp"
#include "kokkos_device_test_support.hpp"
#include "optimizer_test_support.hpp"
#include "transaction_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace configuration = kamerton::kokkos::configuration;
namespace dtypes = kamerton::dtypes;
namespace engine = kamerton::kokkos::engine;
namespace optimizer = kamerton::kokkos::optimizer;
namespace opt_support = kamerton::kokkos::optimizer::test_support;
namespace support = kamerton::kokkos::backend::test_support;
namespace input_support = kamerton::configuration::test_support;
namespace tensorpack = kamerton::kokkos::tensorpack;

namespace {

constexpr tensorpack::ResourceBudget broad_budget{
    .maximum_file_bytes = 1U << 24U,
    .maximum_tensor_count = 128U,
    .maximum_total_payload_bytes = 1U << 23U,
};

static_assert(!std::copy_constructible<optimizer::OptimizerStateDump>);
static_assert(std::movable<optimizer::OptimizerStateDump>);

[[nodiscard]] configuration::AdmittedConfiguration training_configuration() {
  return input_support::admit(input_support::training_text);
}

[[nodiscard]] configuration::AdmittedConfiguration
hybrid_training_configuration() {
  return opt_support::admit_optimizer_variant(
      input_support::training_text,
      configuration::OptimizerVariant::hybrid_blockwise_adamw8bit);
}

using engine::test_support::binary32_payload;
using engine::test_support::record_index;

[[nodiscard]] std::vector<tensorpack::TensorRecord>
records(const optimizer::OptimizerStateDump &dump) {
  return engine::test_support::records_of(
      engine::test_support::read_pack_from_dump(dump, broad_budget));
}

[[nodiscard]] std::size_t
first_moment_index(std::span<const tensorpack::TensorRecord> values) {
  const auto found = std::ranges::find_if(values, [](const auto &record) {
    return record.name().ends_with(".first_moment") &&
           record.shape().size() > 1U;
  });
  REQUIRE(found != values.end());
  return static_cast<std::size_t>(found - values.begin());
}

void require_same_parameter_values(const engine::ParameterRegistry &left,
                                   const engine::ParameterRegistry &right) {
  REQUIRE(left.entries().size() == right.entries().size());
  for (std::size_t parameter = 0U; parameter < left.entries().size();
       ++parameter) {
    const engine::ParameterRegistryEntry &left_entry =
        left.entries()[parameter];
    const engine::ParameterRegistryEntry &right_entry =
        right.entries()[parameter];
    REQUIRE(left_entry.descriptor() == right_entry.descriptor());
    const auto left_host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, left_entry.view().storage());
    const auto right_host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace{}, right_entry.view().storage());
    REQUIRE(left_host.extent(0) == right_host.extent(0));
    for (std::size_t element = 0U; element < left_host.extent(0); ++element) {
      CAPTURE(left_entry.canonical_name());
      CAPTURE(element);
      CHECK(std::bit_cast<std::uint32_t>(left_host(element)) ==
            std::bit_cast<std::uint32_t>(right_host(element)));
    }
  }
}

void require_state_storage_rotated(
    std::span<const kamerton::contracts::StorageIdentity> live_storage,
    const optimizer::OptimizerState &loaded) {
  opt_support::require_all_rotated<kamerton::contracts::StorageIdentity>(
      opt_support::state_storage_identities(loaded), live_storage);
}

[[nodiscard]] optimizer::OptimizerStateArtifact
artifact_for(std::span<const std::byte> bytes,
             const optimizer::OptimizerStateArtifact &authority) {
  return optimizer::OptimizerStateArtifact(
      static_cast<std::uint64_t>(bytes.size()),
      tensorpack::hash_tensor_pack(bytes), authority.compatibility_sha256(),
      engine::ParameterGenerationIdentity(
          authority.parameter_generation_identity().value()),
      authority.optimizer_variant(), authority.update_count());
}

[[nodiscard]] std::vector<std::byte>
replace_record(std::vector<tensorpack::TensorRecord> values, std::size_t index,
               tensorpack::TensorRecord replacement) {
  values[index] = std::move(replacement);
  return tensorpack::write_tensor_pack(values, broad_budget);
}

struct TamperedPack final {
  std::vector<std::byte> bytes;
  optimizer::OptimizerStateArtifact artifact;
};

[[nodiscard]] TamperedPack
tamper_record_prefix(const std::vector<tensorpack::TensorRecord> &original,
                     std::size_t index, std::span<const std::byte> prefix_bytes,
                     const optimizer::OptimizerStateArtifact &authority) {
  const tensorpack::TensorRecord &target = original[index];
  std::vector<std::byte> payload(target.payload().begin(),
                                 target.payload().end());
  REQUIRE(payload.size() >= prefix_bytes.size());
  std::ranges::copy(prefix_bytes, payload.begin());
  std::vector<std::byte> bytes =
      replace_record(original, index,
                     tensorpack::TensorRecord(
                         target.name(), target.element_data_type(),
                         std::vector<std::uint64_t>(target.shape().begin(),
                                                    target.shape().end()),
                         std::move(payload)));
  optimizer::OptimizerStateArtifact artifact = artifact_for(bytes, authority);
  return TamperedPack{std::move(bytes), std::move(artifact)};
}

[[nodiscard]] TamperedPack
tamper_record_metadata(const std::vector<tensorpack::TensorRecord> &original,
                       std::size_t index, std::string name,
                       dtypes::ElementDataType data_type,
                       std::vector<std::uint64_t> shape,
                       const optimizer::OptimizerStateArtifact &authority) {
  const tensorpack::TensorRecord &target = original[index];
  std::vector<std::byte> bytes = replace_record(
      original, index,
      tensorpack::TensorRecord(std::move(name), data_type, std::move(shape),
                               std::vector<std::byte>(target.payload().begin(),
                                                      target.payload().end())));
  optimizer::OptimizerStateArtifact artifact = artifact_for(bytes, authority);
  return TamperedPack{std::move(bytes), std::move(artifact)};
}

struct LiveStateSetup final {
  configuration::AdmittedConfiguration configuration;
  engine::InitializedEngine initialized;
  optimizer::OptimizerState live;
};

struct LivePersistenceState final {
  configuration::AdmittedConfiguration configuration;
  engine::InitializedEngine initialized;
  optimizer::OptimizerState live;
  optimizer::OptimizerStateDump dump;
};

[[nodiscard]] LiveStateSetup
create_live_state(configuration::AdmittedConfiguration configuration) {
  engine::InitializedEngine initialized =
      engine::initialize(configuration, input_support::initialization());
  optimizer::OptimizerState live =
      optimizer::create_state(configuration.model_configuration(),
                              *configuration.optimizer_configuration(),
                              initialized.parameter_registry());
  return {std::move(configuration), std::move(initialized), std::move(live)};
}

[[nodiscard]] LivePersistenceState create_live_persistence_state(
    configuration::AdmittedConfiguration configuration) {
  auto [admitted, initialized, live] =
      create_live_state(std::move(configuration));
  optimizer::OptimizerStateDump dump =
      optimizer::dump_state(admitted, initialized.parameter_registry(), live);
  return {std::move(admitted), std::move(initialized), std::move(live),
          std::move(dump)};
}

} // namespace

TEST_CASE("Should round-trip exact optimizer state when a complete fresh "
          "checkpoint loads") {
  // Given: admitted training authority and its resident parameter/state pair.
  auto [configuration, initialized, live] =
      create_live_state(training_configuration());
  const std::vector<kamerton::contracts::StorageIdentity> live_storage =
      opt_support::state_storage_identities(live);
  optimizer::detail::reset_device_port_instrumentation_for_testing();

  // When: the host checkpoint boundary dumps and reconstructs the full state.
  const optimizer::OptimizerStateDump dump = optimizer::dump_state(
      configuration, initialized.parameter_registry(), live);
  optimizer::OptimizerState loaded =
      optimizer::load_state(configuration, initialized.parameter_registry(),
                            dump.bytes(), dump.artifact());

  // Then: exact bytes, authority, and state values round-trip while every
  // loaded device allocation and snapshot authority is fresh.
  CHECK(dump.artifact().compatibility_sha256() ==
        ::kamerton::configuration::optimizer_state_compatibility(configuration)
            .sha256());
  CHECK(dump.artifact().parameter_generation_identity() ==
        initialized.parameter_generation_identity());
  CHECK(dump.artifact().optimizer_variant() ==
        configuration::OptimizerVariant::adamw32);
  CHECK(dump.artifact().update_count() == 0U);
  CHECK(loaded.parameter_generation_identity() ==
        initialized.parameter_generation_identity());
  CHECK(loaded.state_identity() != live.state_identity());
  require_state_storage_rotated(live_storage, loaded);
  const optimizer::OptimizerStateDump redump = optimizer::dump_state(
      configuration, initialized.parameter_registry(), loaded);
  CHECK(std::ranges::equal(redump.bytes(), dump.bytes()));
  const optimizer::detail::DevicePortTransferCounts transfers =
      optimizer::detail::device_port_transfer_counts_for_testing();
  const std::uint64_t view_count =
      static_cast<std::uint64_t>((live.parameter_states().size() * 2U) + 2U);
  CHECK(transfers.explicit_downloads == view_count * 2U);
  CHECK(transfers.explicit_uploads == view_count);
}

TEST_CASE(
    "Should continue identically when an optimizer checkpoint is restored") {
  // Given: original and freshly restored state for the same resident parameter
  // generation, plus one exact input-and-target gradient authority.
  auto [configuration, initialized, live, checkpoint] =
      create_live_persistence_state(training_configuration());
  const configuration::OptimizerConfiguration &optimizer_configuration =
      *configuration.optimizer_configuration();
  const optimizer::OptimizerState restored =
      optimizer::load_state(configuration, initialized.parameter_registry(),
                            checkpoint.bytes(), checkpoint.artifact());

  const configuration::ModelConfiguration &model =
      configuration.model_configuration();
  const std::uint64_t batch_size = static_cast<std::uint64_t>(
      configuration.workload_configuration()->batch_size());
  const std::uint64_t input_width =
      static_cast<std::uint64_t>(model.input_width());
  const std::uint64_t output_width =
      static_cast<std::uint64_t>(model.output_width());
  const std::vector<float> input_values(
      static_cast<std::size_t>(batch_size * input_width), 0.125F);
  const std::vector<float> target_values(
      static_cast<std::size_t>(batch_size * output_width), -0.25F);
  const backend::DeviceFloatStorage input =
      support::upload(input_values, "optimizer_restore_input");
  const backend::DeviceFloatStorage target =
      support::upload(target_values, "optimizer_restore_target");
  const engine::GraphForwardResult forward = engine::forward(
      initialized,
      opt_support::view(input, std::array{batch_size, input_width}),
      "optimizer.restore.continuation");
  const engine::GraphBackwardResult backward =
      engine::backward(initialized, forward,
                       engine::GraphTarget(opt_support::view(
                           target, std::array{batch_size, output_width})),
                       "optimizer.restore.continuation");
  optimizer::detail::reset_device_port_instrumentation_for_testing();

  // When: both snapshots independently execute the same resident update.
  const optimizer::OptimizerStepCandidate original_candidate =
      optimizer::apply_step(model, optimizer_configuration,
                            initialized.parameter_registry(),
                            backward.gradient_registry(), live,
                            optimizer::OptimizerFreezeSelection({}),
                            optimizer::test_support::synthetic_transaction());
  const optimizer::OptimizerStepCandidate restored_candidate =
      optimizer::apply_step(model, optimizer_configuration,
                            initialized.parameter_registry(),
                            backward.gradient_registry(), restored,
                            optimizer::OptimizerFreezeSelection({}),
                            optimizer::test_support::synthetic_transaction());

  // Then: continuation is byte-exact for parameters, state, and freshness,
  // while ordinary apply performs no host state transfer.
  opt_support::require_transfer_counts(0U, 0U);
  CHECK(original_candidate.parameter_registry().generation_identity() ==
        restored_candidate.parameter_registry().generation_identity());
  require_same_parameter_values(original_candidate.parameter_registry(),
                                restored_candidate.parameter_registry());
  const optimizer::OptimizerStateDump original_state = optimizer::dump_state(
      configuration, original_candidate.parameter_registry(),
      original_candidate.optimizer_state());
  const optimizer::OptimizerStateDump restored_state = optimizer::dump_state(
      configuration, restored_candidate.parameter_registry(),
      restored_candidate.optimizer_state());
  CHECK(std::ranges::equal(original_state.bytes(), restored_state.bytes()));
  CHECK(original_state.artifact().sha256() ==
        restored_state.artifact().sha256());
}

TEST_CASE("Should authenticate hybrid q8 state when checkpoints round-trip or "
          "blocks corrupt") {
  // Given: a real admitted hybrid configuration with q8 matrix moments and an
  // authenticated checkpoint whose live state must remain unchanged.
  auto [configuration, initialized, live, dump] =
      create_live_persistence_state(hybrid_training_configuration());
  const std::vector<kamerton::contracts::StorageIdentity> live_storage =
      opt_support::state_storage_identities(live);
  const auto live_identity = live.state_identity();
  std::vector<tensorpack::TensorRecord> original = records(dump);
  const std::string code_name =
      "input_projection.weight.first_moment.moment_code";
  const std::string scale_name =
      "input_projection.weight.first_moment.moment_scale";
  const std::size_t code_index = record_index(original, code_name);
  const std::size_t scale_index = record_index(original, scale_name);
  const tensorpack::TensorRecord &code = original[code_index];
  const tensorpack::TensorRecord &scale = original[scale_index];
  CHECK(code.element_data_type() == dtypes::ElementDataType::unsigned8);
  CHECK(scale.element_data_type() == dtypes::ElementDataType::binary32);
  REQUIRE(code.payload().size() == 4096U);
  REQUIRE(scale.payload().size() == 16U * sizeof(float));

  // When: the full hybrid inventory is loaded and dumped again.
  optimizer::OptimizerState loaded =
      optimizer::load_state(configuration, initialized.parameter_registry(),
                            dump.bytes(), dump.artifact());
  const optimizer::OptimizerStateDump redump = optimizer::dump_state(
      configuration, initialized.parameter_registry(), loaded);

  // Then: exact q8 codes/scales round-trip into entirely fresh allocations.
  CHECK(dump.artifact().optimizer_variant() ==
        configuration::OptimizerVariant::hybrid_blockwise_adamw8bit);
  CHECK(std::ranges::equal(redump.bytes(), dump.bytes()));
  require_state_storage_rotated(live_storage, loaded);

  // Given: two independently re-authenticated TensorPacks that violate the q8
  // zero-block and nonzero-scale endpoint rules rather than only the outer SHA.
  const std::array<std::byte, 1U> noncanonical_byte{std::byte{128U}};
  const TamperedPack noncanonical_code = tamper_record_prefix(
      original, code_index, noncanonical_byte, dump.artifact());
  const TamperedPack missing_endpoint = tamper_record_prefix(
      original, scale_index, binary32_payload(1.0F), dump.artifact());

  // When: opt_support::require_optimizer_error exercises the stated case
  // inputs.
  for (const auto *tampered : {&noncanonical_code, &missing_endpoint}) {
    // Then: both malformed states refuse before publication; an injected
    // partial upload also leaves the original live state and authority
    // untouched.
    opt_support::require_optimizer_error(
        [&] {
          static_cast<void>(optimizer::load_state(
              configuration, initialized.parameter_registry(), tampered->bytes,
              tampered->artifact));
        },
        optimizer::OptimizerErrorCode::invalid_state);
  }
  optimizer::detail::set_device_port_failure_for_testing(
      optimizer::detail::DevicePortFailurePoint::
          after_first_private_allocation);
  opt_support::require_optimizer_error(
      [&] {
        static_cast<void>(optimizer::load_state(
            configuration, initialized.parameter_registry(), dump.bytes(),
            dump.artifact()));
      },
      optimizer::OptimizerErrorCode::runtime_failure);
  optimizer::detail::set_device_port_failure_for_testing(
      optimizer::detail::DevicePortFailurePoint::none);
  CHECK(opt_support::state_storage_identities(live) == live_storage);
  CHECK(live.state_identity() == live_identity);
  CHECK(live.cohort_ages().update_count() == 0U);
}

TEST_CASE("Should refuse optimizer artifacts when authority format or values "
          "are invalid") {
  // Given: one valid dump and independently rebuilt authenticated mutations.
  auto [configuration, initialized, live, dump] =
      create_live_persistence_state(training_configuration());
  std::vector<tensorpack::TensorRecord> original = records(dump);
  const std::size_t index = first_moment_index(original);
  const tensorpack::TensorRecord &moment = original[index];

  const TamperedPack nonfinite = tamper_record_prefix(
      original, index, binary32_payload(std::numeric_limits<float>::infinity()),
      dump.artifact());

  const std::size_t second_index = record_index(
      original, "blocks.00000000.down_projection.weight.second_moment");
  const TamperedPack negative_second = tamper_record_prefix(
      original, second_index, binary32_payload(-1.0F), dump.artifact());

  const std::size_t product_index =
      record_index(original, "optimizer_state.first_beta_product");
  const TamperedPack invalid_product = tamper_record_prefix(
      original, product_index,
      binary32_payload(std::bit_cast<float>(0x8000'0000U)), dump.artifact());

  const std::vector<std::uint64_t> moment_shape(moment.shape().begin(),
                                                moment.shape().end());
  const TamperedPack wrong_shape = tamper_record_metadata(
      original, index, moment.name(), moment.element_data_type(),
      std::vector<std::uint64_t>{moment.element_count()}, dump.artifact());
  const TamperedPack wrong_dtype = tamper_record_metadata(
      original, index, moment.name(), dtypes::ElementDataType::unsigned32,
      moment_shape, dump.artifact());
  const TamperedPack wrong_name = tamper_record_metadata(
      original, index, "foreign.first_moment", moment.element_data_type(),
      moment_shape, dump.artifact());

  std::vector<std::byte> truncated(dump.bytes().begin(), dump.bytes().end());
  truncated.pop_back();
  const optimizer::OptimizerStateArtifact truncated_artifact(
      static_cast<std::uint64_t>(truncated.size()), dump.artifact().sha256(),
      dump.artifact().compatibility_sha256(),
      engine::ParameterGenerationIdentity(
          dump.artifact().parameter_generation_identity().value()),
      dump.artifact().optimizer_variant(), dump.artifact().update_count());

  struct LoadRefusalCase final {
    std::string_view case_id;
    std::span<const std::byte> bytes;
    optimizer::OptimizerStateArtifact artifact;
    optimizer::OptimizerErrorCode code;
  };
  const auto &base_artifact = dump.artifact();
  const std::array refusals{
      LoadRefusalCase{
          "compatibility_mismatch", dump.bytes(),
          optimizer::OptimizerStateArtifact(
              base_artifact.byte_count(), base_artifact.sha256(),
              std::string(64U, '0'),
              engine::ParameterGenerationIdentity(
                  base_artifact.parameter_generation_identity().value()),
              base_artifact.optimizer_variant(), base_artifact.update_count()),
          optimizer::OptimizerErrorCode::artifact_mismatch},
      LoadRefusalCase{
          "generation_mismatch", dump.bytes(),
          optimizer::OptimizerStateArtifact(
              base_artifact.byte_count(), base_artifact.sha256(),
              base_artifact.compatibility_sha256(),
              engine::ParameterGenerationIdentity(std::string(64U, 'f')),
              base_artifact.optimizer_variant(), base_artifact.update_count()),
          optimizer::OptimizerErrorCode::artifact_mismatch},
      LoadRefusalCase{
          "variant_mismatch", dump.bytes(),
          optimizer::OptimizerStateArtifact(
              base_artifact.byte_count(), base_artifact.sha256(),
              base_artifact.compatibility_sha256(),
              engine::ParameterGenerationIdentity(
                  base_artifact.parameter_generation_identity().value()),
              configuration::OptimizerVariant::hybrid_blockwise_adamw8bit,
              base_artifact.update_count()),
          optimizer::OptimizerErrorCode::artifact_mismatch},
      LoadRefusalCase{
          "update_count_mismatch", dump.bytes(),
          optimizer::OptimizerStateArtifact(
              base_artifact.byte_count(), base_artifact.sha256(),
              base_artifact.compatibility_sha256(),
              engine::ParameterGenerationIdentity(
                  base_artifact.parameter_generation_identity().value()),
              base_artifact.optimizer_variant(),
              base_artifact.update_count() + 1U),
          optimizer::OptimizerErrorCode::artifact_mismatch},
      LoadRefusalCase{"truncated", truncated, truncated_artifact,
                      optimizer::OptimizerErrorCode::tensorpack_refused},
      LoadRefusalCase{"wrong_name", wrong_name.bytes, wrong_name.artifact,
                      optimizer::OptimizerErrorCode::inventory_mismatch},
      LoadRefusalCase{"wrong_shape", wrong_shape.bytes, wrong_shape.artifact,
                      optimizer::OptimizerErrorCode::inventory_mismatch},
      LoadRefusalCase{"wrong_dtype", wrong_dtype.bytes, wrong_dtype.artifact,
                      optimizer::OptimizerErrorCode::inventory_mismatch},
      LoadRefusalCase{"nonfinite", nonfinite.bytes, nonfinite.artifact,
                      optimizer::OptimizerErrorCode::nonfinite_value},
      LoadRefusalCase{"negative_second", negative_second.bytes,
                      negative_second.artifact,
                      optimizer::OptimizerErrorCode::invalid_state},
      LoadRefusalCase{"invalid_product", invalid_product.bytes,
                      invalid_product.artifact,
                      optimizer::OptimizerErrorCode::invalid_state},
  };

  // When: opt_support::require_optimizer_error exercises the stated case
  // inputs.
  // Then: outer authority, TensorPack integrity, inventory metadata, and finite
  // payloads each fail at a typed boundary before a result is returned.
  for (const auto &entry : refusals) {
    INFO(entry.case_id);
    opt_support::require_optimizer_error(
        [&] {
          static_cast<void>(optimizer::load_state(
              configuration, initialized.parameter_registry(), entry.bytes,
              entry.artifact));
        },
        entry.code);
  }
}

TEST_CASE("Should permit only explicit state transfer when device offload is "
          "observed") {
  // Given: one valid checkpoint and live state whose allocations must survive
  // both a forbidden ordinary transfer and an injected partial load failure.
  auto [configuration, initialized, live, dump] =
      create_live_persistence_state(training_configuration());
  const std::vector<kamerton::contracts::StorageIdentity> live_storage =
      opt_support::state_storage_identities(live);
  const auto live_identity = live.state_identity();
  optimizer::detail::reset_device_port_instrumentation_for_testing();

  // When: run exercises the stated case inputs.
  const optimizer::OptimizerTensorView &view =
      live.parameter_states().front().first_moment();
  // Then: ordinary training cannot name the host transfer route and does
  // not count as a transfer.
  opt_support::require_optimizer_error(
      [&] {
        static_cast<void>(optimizer::detail::download_explicit_state_view(
            view,
            view.descriptor().shape().checked_element_count() * sizeof(float),
            optimizer::detail::StateTransferPurpose::ordinary_training));
      },
      optimizer::OptimizerErrorCode::runtime_failure);
  opt_support::require_transfer_counts(0U, 0U);

  // When: load fails after the first private allocation.
  optimizer::detail::set_device_port_failure_for_testing(
      optimizer::detail::DevicePortFailurePoint::
          after_first_private_allocation);
  opt_support::require_optimizer_error(
      [&] {
        static_cast<void>(optimizer::load_state(
            configuration, initialized.parameter_registry(), dump.bytes(),
            dump.artifact()));
      },
      optimizer::OptimizerErrorCode::runtime_failure);

  // Then: no result was published, the live state is unchanged, and retry can
  // construct a complete fresh candidate.
  CHECK(opt_support::state_storage_identities(live) == live_storage);
  CHECK(live.state_identity() == live_identity);
  CHECK(live.cohort_ages().update_count() == 0U);
  optimizer::detail::set_device_port_failure_for_testing(
      optimizer::detail::DevicePortFailurePoint::none);
  const optimizer::OptimizerState retried =
      optimizer::load_state(configuration, initialized.parameter_registry(),
                            dump.bytes(), dump.artifact());
  CHECK(retried.state_identity() != live.state_identity());
  CHECK(retried.parameter_generation_identity() ==
        live.parameter_generation_identity());
}
