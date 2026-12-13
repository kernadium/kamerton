// source-exception: rules=SOURCE_MODULE_SIZE; reason=One fixture; owner=Kokkos
// One state-artifact fixture joins exact registry identity, physical allocation
// preservation and retained-cache no-replay admission controls. Splitting this
// fixture would duplicate its shared setup or separate coupled authority and
// exact-store assertions.
#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../../test/current_configuration_test_support.hpp"
#include "engine_test_support.hpp"
#include "kamerton/contracts/element_data_type.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/kokkos/configuration/model_configuration.hpp"
#include "kamerton/kokkos/configuration/parameter_shape_plan.hpp"
#include "kamerton/kokkos/engine/activation_cache.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/kokkos/engine/gradient_state.hpp"
#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/kokkos/tensorpack/tensorpack.hpp"
#include "kokkos_device_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace configuration = kamerton::kokkos::configuration;
namespace contracts = kamerton::contracts;
namespace engine = kamerton::kokkos::engine;
namespace engine_support = kamerton::kokkos::engine::test_support;
namespace support = kamerton::kokkos::backend::test_support;
namespace input_support = kamerton::configuration::test_support;
namespace tensorpack = kamerton::kokkos::tensorpack;

namespace {

static_assert(!std::copy_constructible<engine::EngineStateDump>);
static_assert(std::movable<engine::EngineStateDump>);
static_assert(std::is_same_v<typename backend::DeviceFloatStorage::memory_space,
                             backend::DeviceMemorySpace>);

struct SeededUnitFixture final {
  configuration::AdmittedConfiguration configuration;
  engine::InitializedEngine owner;
  backend::DeviceFloatStorage input;
  backend::DeviceFloatStorage target;

  SeededUnitFixture(std::string_view input_label, std::string_view target_label)
      : configuration(input_support::graph_configuration(
            engine_support::unit_model(), 1)),
        owner(engine::initialize(configuration,
                                 input_support::initialization(43U))),
        input(support::upload(std::array<float, 1U>{0.25F}, input_label)),
        target(support::upload(std::array<float, 1U>{0.75F}, target_label)) {}
};

TEST_CASE(
    "Should adopt fresh HIP storage when a complete generation authenticates") {
  // Given: one canonical dump changed to a different finite generation and a
  // live engine with outstanding graph authority over its original storage.
  const configuration::ModelConfiguration configured_model =
      engine_support::unit_model();
  engine::InitializedEngine source = engine::initialize(
      input_support::graph_configuration(configured_model, 1),
      input_support::initialization(0U));
  const engine::EngineStateDump source_dump = engine::dump_state(source);
  const tensorpack::TensorPack source_pack =
      engine_support::read_pack_from_dump(source_dump);
  std::vector<tensorpack::TensorRecord> changed_records =
      engine_support::records_of(source_pack);
  const std::size_t changed_index =
      engine_support::record_index(changed_records, "input_projection.weight");
  const tensorpack::TensorRecord &original = changed_records[changed_index];
  changed_records[changed_index] = tensorpack::TensorRecord(
      original.name(), contracts::ElementDataType::binary32,
      std::vector<std::uint64_t>(original.shape().begin(),
                                 original.shape().end()),
      engine_support::binary32_payload(0.25F));
  const std::vector<std::byte> changed_bytes =
      engine_support::encode_pack(changed_records);
  const std::string changed_sha = tensorpack::hash_tensor_pack(changed_bytes);
  const tensorpack::TensorPack changed_pack = tensorpack::read_tensor_pack(
      changed_bytes, changed_sha, engine_support::broad_budget);
  const engine::ParameterGenerationIdentity changed_generation =
      engine_support::generation_for(configured_model, changed_pack);
  const engine::EngineStateArtifact changed_artifact =
      engine_support::artifact_for(changed_bytes, changed_generation,
                                   configured_model);

  engine::InitializedEngine live = engine::initialize(
      input_support::graph_configuration(configured_model, 1),
      input_support::initialization(0U));
  const std::vector<backend::ConstDeviceFloatStorage> prior_allocations =
      engine_support::retain_parameter_allocations(live);
  const auto input_storage =
      support::upload(std::array<float, 1U>{0.5F}, "state_positive_input");
  const auto target_storage =
      support::upload(std::array<float, 1U>{0.0F}, "state_positive_target");
  const engine::GraphForwardResult stale_forward =
      engine::forward(live, support::matrix_view(input_storage, 1U, 1U),
                      "state.positive.stale");

  // When: load authenticates every host field, uploads the complete candidate,
  // and only then replaces the live registry.
  engine::load_state(live, changed_bytes, changed_artifact);

  // Then: the changed generation round-trips exactly, every allocation is
  // fresh while the old ones remain retained, and stale backward is refused.
  CHECK(live.parameter_generation_identity() == changed_generation);
  REQUIRE(live.parameter_registry().entries().size() ==
          prior_allocations.size());
  for (std::size_t index = 0U; index < prior_allocations.size(); ++index) {
    CHECK(live.parameter_registry().entries()[index].view().storage().data() !=
          prior_allocations[index].data());
  }
  const engine::EngineStateDump observed = engine::dump_state(live);
  CHECK(std::ranges::equal(observed.bytes(), changed_bytes));
  CHECK(observed.artifact().sha256() == changed_sha);
  CHECK(observed.artifact().parameter_fingerprint() ==
        changed_generation.value());
  CHECK(observed.artifact().model_configuration() == configured_model);
  engine_support::require_backward_refusal(
      live, stale_forward, engine_support::scalar_target(target_storage),
      "state.positive.stale");
  const engine::GraphForwardResult fresh_forward =
      engine::forward(live, support::matrix_view(input_storage, 1U, 1U),
                      "state.positive.fresh");
  const engine::GraphBackwardResult fresh_backward = engine::backward(
      live, fresh_forward, engine_support::scalar_target(target_storage),
      "state.positive.fresh");
  CHECK(
      std::isfinite(engine_support::scalar_fp32_value(fresh_backward.loss())));
}

TEST_CASE("Should preserve distinct freshness when checkpoint contents are "
          "identical") {
  // Given: one exact parameter checkpoint and an independently authenticated
  // post-apply freshness identity for those same bytes.
  const configuration::ModelConfiguration configured_model =
      engine_support::unit_model();
  engine::InitializedEngine source = engine::initialize(
      input_support::graph_configuration(configured_model, 1),
      input_support::initialization(0U));
  const engine::EngineStateDump source_dump = engine::dump_state(source);
  std::string post_apply_generation(64U, 'd');
  if (post_apply_generation == source_dump.artifact().parameter_fingerprint()) {
    post_apply_generation.assign(64U, 'e');
  }
  const engine::EngineStateArtifact post_apply_artifact(
      source_dump.artifact().byte_count(), source_dump.artifact().sha256(),
      engine::ParameterGenerationIdentity(post_apply_generation),
      source_dump.artifact().parameter_fingerprint(), configured_model);
  engine::InitializedEngine target = engine::initialize(
      input_support::graph_configuration(configured_model, 1),
      input_support::initialization(0U));

  // When: load authenticates content before adopting the retained generation,
  // and dump explicitly captures both identities again.
  engine::load_state(target, source_dump.bytes(), post_apply_artifact);
  const engine::EngineStateDump round_trip = engine::dump_state(target);

  // Then: resident freshness survives without being reinterpreted as a
  // parameter-payload hash, while canonical TensorPack bytes remain exact.
  CHECK(target.parameter_generation_identity().value() ==
        post_apply_generation);
  CHECK(round_trip.artifact().parameter_generation_identity().value() ==
        post_apply_generation);
  CHECK(round_trip.artifact().parameter_fingerprint() ==
        source_dump.artifact().parameter_fingerprint());
  CHECK(round_trip.artifact().parameter_generation_identity().value() !=
        round_trip.artifact().parameter_fingerprint());
  CHECK(std::ranges::equal(round_trip.bytes(), source_dump.bytes()));
}

TEST_CASE("Should preserve registry and cache when state admission refuses") {
  // Given: one live cache, its exact dump, and authenticated mutations at each
  // configuration, container, inventory, finite-value, and generation seam.
  const configuration::ModelConfiguration configured_model =
      engine_support::unit_model();
  engine::InitializedEngine live = engine::initialize(
      input_support::graph_configuration(configured_model, 1),
      input_support::initialization(0U));
  const engine::EngineStateDump original_dump = engine::dump_state(live);
  const tensorpack::TensorPack original_pack =
      engine_support::read_pack_from_dump(original_dump);
  const std::vector<backend::ConstDeviceFloatStorage> retained_allocations =
      engine_support::retain_parameter_allocations(live);
  const std::string retained_generation =
      live.parameter_generation_identity().value();
  const auto input_storage =
      support::upload(std::array<float, 1U>{0.5F}, "state_negative_input");
  const auto target_storage =
      support::upload(std::array<float, 1U>{0.0F}, "state_negative_target");
  const engine::GraphForwardResult retained_forward =
      engine::forward(live, support::matrix_view(input_storage, 1U, 1U),
                      "state.negative.retry");

  const auto require_preserved = [&] {
    CHECK(live.parameter_generation_identity().value() == retained_generation);
    engine_support::require_same_allocations(live, retained_allocations);
  };

  const engine::EngineStateArtifact false_extent(
      original_dump.artifact().byte_count() + 1U,
      original_dump.artifact().sha256(),
      engine::ParameterGenerationIdentity(retained_generation),
      original_dump.artifact().parameter_fingerprint(), configured_model);
  engine_support::require_engine_error(
      [&] { engine::load_state(live, original_dump.bytes(), false_extent); },
      engine::EngineErrorCode::artifact_byte_count_mismatch);
  require_preserved();

  const engine::EngineStateArtifact foreign_configuration(
      original_dump.artifact().byte_count(), original_dump.artifact().sha256(),
      engine::ParameterGenerationIdentity(retained_generation),
      original_dump.artifact().parameter_fingerprint(),
      engine_support::unit_model(false));
  engine_support::require_engine_error(
      [&] {
        engine::load_state(live, original_dump.bytes(), foreign_configuration);
      },
      engine::EngineErrorCode::state_configuration_mismatch);
  require_preserved();

  std::string false_sha = original_dump.artifact().sha256();
  false_sha.front() = false_sha.front() == '0' ? '1' : '0';
  const engine::EngineStateArtifact false_digest(
      original_dump.artifact().byte_count(), std::move(false_sha),
      engine::ParameterGenerationIdentity(retained_generation),
      original_dump.artifact().parameter_fingerprint(), configured_model);
  engine_support::require_engine_error(
      [&] { engine::load_state(live, original_dump.bytes(), false_digest); },
      engine::EngineErrorCode::tensorpack_refused);
  require_preserved();

  std::vector<std::byte> truncated(original_dump.bytes().begin(),
                                   original_dump.bytes().end() - 1);
  const engine::EngineStateArtifact truncated_artifact =
      engine_support::artifact_for(
          truncated, original_dump.artifact().parameter_generation_identity(),
          configured_model);
  engine_support::require_engine_error(
      [&] { engine::load_state(live, truncated, truncated_artifact); },
      engine::EngineErrorCode::tensorpack_refused);
  require_preserved();

  const auto require_record_refusal =
      [&](std::vector<tensorpack::TensorRecord> changed,
          engine::EngineErrorCode expected) {
        const std::vector<std::byte> bytes =
            engine_support::encode_pack(changed);
        const engine::EngineStateArtifact artifact =
            engine_support::artifact_for(
                bytes, original_dump.artifact().parameter_generation_identity(),
                configured_model);
        engine_support::require_engine_error(
            [&] { engine::load_state(live, bytes, artifact); }, expected);
        require_preserved();
      };

  const auto original_records = engine_support::records_of(original_pack);
  const std::size_t first_index =
      engine_support::record_index(original_records, "input_projection.weight");
  const auto require_mutated_weight = [&](std::string record_name,
                                          contracts::ElementDataType dtype,
                                          std::vector<std::uint64_t> shape,
                                          std::vector<std::byte> payload,
                                          engine::EngineErrorCode expected) {
    auto mutated = original_records;
    mutated[first_index] = tensorpack::TensorRecord(
        std::move(record_name), dtype, std::move(shape), std::move(payload));
    require_record_refusal(std::move(mutated), expected);
  };
  const auto &first_record = original_records[first_index];
  require_mutated_weight(
      "foreign.weight", first_record.element_data_type(),
      std::vector<std::uint64_t>(first_record.shape().begin(),
                                 first_record.shape().end()),
      std::vector<std::byte>(first_record.payload().begin(),
                             first_record.payload().end()),
      engine::EngineErrorCode::parameter_inventory_mismatch);
  require_mutated_weight("input_projection.weight",
                         contracts::ElementDataType::binary32, {1U},
                         std::vector<std::byte>(4U),
                         engine::EngineErrorCode::parameter_inventory_mismatch);
  require_mutated_weight(
      "input_projection.weight", contracts::ElementDataType::binary32, {1U, 2U},
      std::vector<std::byte>(8U), engine::EngineErrorCode::tensorpack_refused);
  require_mutated_weight("input_projection.weight",
                         contracts::ElementDataType::binary16, {1U, 1U},
                         std::vector<std::byte>(2U),
                         engine::EngineErrorCode::parameter_inventory_mismatch);
  require_mutated_weight(
      "input_projection.weight", contracts::ElementDataType::binary32, {1U, 1U},
      engine_support::binary32_payload(std::numeric_limits<float>::infinity()),
      engine::EngineErrorCode::nonfinite_parameter);

  std::string false_fingerprint =
      original_dump.artifact().parameter_fingerprint();
  false_fingerprint.front() = false_fingerprint.front() == '0' ? '1' : '0';
  const engine::EngineStateArtifact false_content_fingerprint(
      original_dump.artifact().byte_count(), original_dump.artifact().sha256(),
      engine::ParameterGenerationIdentity(retained_generation),
      std::move(false_fingerprint), configured_model);
  engine_support::require_engine_error(
      [&] {
        engine::load_state(live, original_dump.bytes(),
                           false_content_fingerprint);
      },
      engine::EngineErrorCode::parameter_fingerprint_mismatch);
  require_preserved();

  // When: engine::backward exercises the stated case inputs.
  const engine::GraphBackwardResult retry = engine::backward(
      live, retained_forward, engine_support::scalar_target(target_storage),
      "state.negative.retry");
  // Then: all failures left the old cache retryable; consuming it works,
  // and the unmodified state can subsequently be loaded successfully.
  CHECK(std::isfinite(engine_support::scalar_fp32_value(retry.loss())));
  const engine::GraphForwardResult same_generation_stale =
      engine::forward(live, support::matrix_view(input_storage, 1U, 1U),
                      "state.same.generation.stale");
  engine::load_state(live, original_dump.bytes(), original_dump.artifact());
  CHECK(live.parameter_generation_identity().value() == retained_generation);
  engine_support::require_backward_refusal(
      live, same_generation_stale,
      engine_support::scalar_target(target_storage),
      "state.same.generation.stale");
  const engine::EngineStateDump retried = engine::dump_state(live);
  CHECK(std::ranges::equal(retried.bytes(), original_dump.bytes()));
}

TEST_CASE("Should avoid forward arithmetic when retained activation state is "
          "restored") {
  // Given: the explicit source-state and input fixtures declared for this case.

  // When: input_support::graph_configuration exercises the stated case inputs.
  SeededUnitFixture seeded("activation_snapshot_input",
                           "activation_snapshot_target");
  auto &configuration = seeded.configuration;
  auto &source = seeded.owner;
  const auto parameters = engine::dump_state(source);
  const auto original =
      engine::forward(source, support::matrix_view(seeded.input, 1U, 1U),
                      "activation.snapshot");
  const auto retained = engine::dump_activation_cache(source, original);
  const auto budget = engine::activation_cache_resource_budget(
      configuration.model_configuration(),
      *configuration.workload_configuration());
  const auto bytes = engine_support::encode_pack(retained, budget);
  const auto pack = tensorpack::read_tensor_pack(
      bytes, tensorpack::hash_tensor_pack(bytes), budget);
  auto restored_owner = engine::load_parameters(
      configuration, parameters.bytes(), parameters.artifact().sha256());
  const auto restored = engine::load_activation_cache(
      restored_owner, pack, source.parameter_generation_identity(),
      "activation.snapshot");
  const auto recaptured =
      engine::dump_activation_cache(restored_owner, restored);
  // Then: the checks verify avoid forward arithmetic.
  CHECK(engine_support::encode_pack(recaptured, budget) == bytes);
  engine_support::require_engine_error(
      [&] {
        static_cast<void>(engine::load_activation_cache(
            restored_owner, pack, source.parameter_generation_identity(),
            "activation.snapshot"));
      },
      engine::EngineErrorCode::outstanding_activation_cache);
  const auto target_view = engine_support::scalar_target(seeded.target);
  const auto expected =
      engine::backward(source, original, target_view, "activation.snapshot");
  const auto actual = engine::backward(restored_owner, restored, target_view,
                                       "activation.snapshot");
  CHECK(engine::dump_gradients(actual.gradient_registry()) ==
        engine::dump_gradients(expected.gradient_registry()));
  engine_support::require_backward_refusal(restored_owner, restored,
                                           target_view, "activation.snapshot");

  // A deliberately changed, finite retained output proves restoration reads
  // stored values rather than silently recomputing a forward prediction.
  auto changed = retained;
  const auto index = engine_support::record_index(changed, "output");
  changed[index] = tensorpack::TensorRecord(
      "output", contracts::ElementDataType::binary32, {1U, 1U},
      engine_support::binary32_payload(0.875F));
  const auto changed_pack = engine_support::read_encoded_pack(changed, budget);
  auto changed_owner = engine::load_parameters(
      configuration, parameters.bytes(), parameters.artifact().sha256());
  const auto changed_forward = engine::load_activation_cache(
      changed_owner, changed_pack, source.parameter_generation_identity(),
      "activation.snapshot");
  CHECK(engine_support::scalar_fp32_value(std::get<backend::DeviceTensorView>(
            changed_forward.output())) == 0.875F);
}

TEST_CASE(
    "Should preserve forward authority when gradient snapshots are restored") {
  // Given: the explicit source-state and input fixtures declared for this case.

  // When: input_support::graph_configuration exercises the stated case inputs.
  SeededUnitFixture seeded("gradient_snapshot_input",
                           "gradient_snapshot_target");
  auto &live = seeded.owner;
  const auto &input = seeded.input;
  const auto &target = seeded.target;
  const auto forward = engine::forward(
      live, support::matrix_view(input, 1U, 1U), "gradient.snapshot");
  const auto backward =
      engine::backward(live, forward, engine_support::scalar_target(target),
                       "gradient.snapshot");
  const auto bytes = engine::dump_gradients(backward.gradient_registry());
  const auto sha = tensorpack::hash_tensor_pack(bytes);
  const auto retained = engine::forward(
      live, support::matrix_view(input, 1U, 1U), "gradient.snapshot.retry");
  const auto allocations = engine_support::retain_parameter_allocations(live);
  const auto restored =
      engine::load_gradients(live, bytes, sha, "gradient.snapshot");
  // Then: the checks verify preserve forward authority.
  CHECK(restored.source_parameter_generation_identity() ==
        live.parameter_generation_identity());
  CHECK(engine::dump_gradients(restored) == bytes);

  const auto pack =
      tensorpack::read_tensor_pack(bytes, sha, engine_support::broad_budget);
  auto incomplete = engine_support::records_of(pack);
  incomplete.erase(incomplete.begin());
  const auto rejected = engine_support::encode_pack(incomplete);
  engine_support::require_engine_error(
      [&] {
        static_cast<void>(engine::load_gradients(
            live, rejected, tensorpack::hash_tensor_pack(rejected),
            "gradient.snapshot"));
      },
      engine::EngineErrorCode::gradient_inventory_mismatch);
  engine_support::require_engine_error(
      [&] {
        static_cast<void>(
            engine::load_gradients(live, bytes, sha, "../not-a-batch"));
      },
      engine::EngineErrorCode::invalid_batch_identity);
  engine_support::require_same_allocations(live, allocations);
  const auto retry =
      engine::backward(live, retained, engine_support::scalar_target(target),
                       "gradient.snapshot.retry");
  CHECK(engine::dump_gradients(retry.gradient_registry()) == bytes);
}

TEST_CASE("Should retain seedless parameter authority when exact parameter "
          "bytes load") {
  // Given: the explicit source-state and input fixtures declared for this case.

  // When: input_support::graph_configuration exercises the stated case inputs.
  const auto configuration =
      input_support::graph_configuration(engine_support::unit_model(), 1);
  const auto source =
      engine::initialize(configuration, input_support::initialization(43U));
  const auto snapshot = engine::dump_state(source);
  const auto loaded = engine::load_parameters(configuration, snapshot.bytes(),
                                              snapshot.artifact().sha256());
  const auto loaded_snapshot = engine::dump_state(loaded);
  // Then: the checks verify retain seedless parameter authority.
  CHECK(std::ranges::equal(loaded_snapshot.bytes(), snapshot.bytes()));
  engine_support::require_engine_error(
      [&] { static_cast<void>(loaded.initialization_input()); },
      engine::EngineErrorCode::graph_operation_refused);
}

TEST_CASE("Should reject state artifacts when their digest spelling is "
          "noncanonical") {
  // Given: the explicit source-state and input fixtures declared for this case.

  // When: require_engine_error exercises the stated case inputs.
  // Then: the checks verify reject state artifacts.
  engine_support::require_engine_error(
      [] {
        static_cast<void>(engine::EngineStateArtifact(
            1U, std::string(64U, 'A'),
            engine::ParameterGenerationIdentity(std::string(64U, '0')),
            std::string(64U, '0'), engine_support::unit_model()));
      },
      engine::EngineErrorCode::invalid_state_sha256);
}

} // namespace
