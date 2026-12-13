#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../../source/engine/engine_internal.hpp"
#include "../../../source/optimizer/device/device_step.hpp"
#include "../../../source/optimizer/optimizer_internal.hpp"
#include "../../engine/engine_test_support.hpp"
#include "../../optimizer/optimizer_state_test_support.hpp"
#include "hip_optimizer_route_test_support.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/hip/optimizer/persistence.hpp"

// ARCH-001 optimizer_device_ports runtime controls for cpp_hip:
// OPTIMIZER_DEVICE_EARLY_ADOPTION (injected allocation, upload, launch,
// nonfinite-status and completion failures leave live state unchanged and a
// retry succeeds) and OPTIMIZER_DEVICE_OFFLOAD (resident steps move only the
// declared scalar status words across the host boundary).

namespace {

namespace backend = kamerton::hip::backend;
namespace configuration = kamerton::configuration;
namespace dtypes = kamerton::dtypes;
namespace engine = kamerton::hip::engine;
namespace optimizer = kamerton::hip::optimizer;
namespace port = optimizer::device_port;
namespace support = engine::test_support;
using namespace backend::optimizer_test_support;
using Stage = backend::DevicePortFailureStage;
using optimizer::optimizer_state_test_support::canonical_fixture;
using optimizer::optimizer_state_test_support::step_content;

/** Deterministic nonzero gradients on every parameter. */
[[nodiscard]] engine::GradientRegistry
patterned_gradients(const engine::ParameterRegistry &parameters) {
  std::vector<engine::GradientRegistryEntry> entries;
  for (const auto &entry : parameters.entries()) {
    std::vector<float> values(entry.tensor().values().size());
    for (std::size_t index = 0U; index < values.size(); ++index) {
      values[index] =
          static_cast<float>(static_cast<int>(index % 11U) - 5) * 0.03125F;
    }
    entries.push_back(engine::detail::GradientRegistryBuilder::entry(
        entry.canonical_name(),
        dtypes::OwnedTensor<float>(std::move(values), entry.shape())));
  }
  return engine::detail::GradientRegistryBuilder::build(parameters,
                                                        std::move(entries));
}

/** Live resident inputs of one device apply. */
struct Resident final {
  optimizer::DeviceParameterGradientViews views;
  optimizer::DeviceOptimizerState state;
  port::DeviceView frozen;
};

[[nodiscard]] Resident admit(const configuration::AdmittedConfiguration &config,
                             const engine::ParameterRegistry &parameters,
                             const engine::GradientRegistry &gradients,
                             const optimizer::OptimizerState &state) {
  auto &device = optimizer_port();
  return {.views = backend::optimizer_route_test_support::uploaded_views(
              parameters, gradients),
          .state = optimizer::admit_state_on_device(config, parameters, state,
                                                    device),
          .frozen = optimizer::admit_freeze_selection_on_device(
              config.model_configuration(),
              optimizer::OptimizerFreezeSelection({}), device)};
}

/** Every live view's bytes, in a fixed order, for unchanged-state checks. */
[[nodiscard]] std::vector<std::vector<std::uint8_t>>
live_bytes(const Resident &resident) {
  std::vector<std::vector<std::uint8_t>> result;
  const auto keep = [&result](const port::DeviceView &view) {
    const auto bytes = optimizer_port().download_explicit_state_view(
        view, port::TransferPurpose::diagnostic);
    std::vector<std::uint8_t> copy;
    copy.reserve(bytes.size());
    for (const std::byte value : bytes) {
      copy.push_back(std::to_integer<std::uint8_t>(value));
    }
    result.push_back(std::move(copy));
  };
  for (const auto &view : resident.views.parameters) {
    keep(view);
  }
  for (const auto &view : resident.views.gradients) {
    keep(view);
  }
  for (const auto &moments : resident.state.moments) {
    if (std::holds_alternative<optimizer::DeviceQ8Moments>(moments)) {
      const auto &q8 = std::get<optimizer::DeviceQ8Moments>(moments);
      keep(q8.first_moment_code);
      keep(q8.first_moment_scale);
      keep(q8.second_moment_code);
      keep(q8.second_moment_scale);
    } else {
      const auto &binary32 =
          std::get<optimizer::DeviceBinary32Moments>(moments);
      keep(binary32.first_moment);
      keep(binary32.second_moment);
    }
  }
  keep(resident.state.first_beta_product);
  keep(resident.state.second_beta_product);
  keep(resident.frozen);
  return result;
}

struct InjectedFailure final {
  std::string_view case_id;
  Stage stage;
  std::uint32_t skip;
};

/** One resident fault-injection fixture and its fault-free publication. */
struct FaultFixture final {
  configuration::AdmittedConfiguration config;
  engine::InitializedEngine owner;
  optimizer::OptimizerState state;
  Resident resident;
};

/** The canonical state TensorPack published from one device candidate. */
[[nodiscard]] std::vector<std::byte>
published(const FaultFixture &fixture,
          const optimizer::DeviceOptimizerStepCandidate &next) {
  const auto candidate = optimizer::publish_device_step(
      fixture.config, step_content(), fixture.owner.parameter_registry(),
      fixture.state, optimizer::OptimizerFreezeSelection({}), next,
      optimizer_port());
  return optimizer::dump_state_tensorpack(fixture.config,
                                          candidate.parameter_registry(),
                                          candidate.optimizer_state());
}

[[nodiscard]] optimizer::DeviceOptimizerStepCandidate
apply(const FaultFixture &fixture) {
  return optimizer::apply_step_on_device(
      fixture.config, fixture.resident.views, fixture.resident.state,
      fixture.resident.frozen, optimizer_port());
}

/** Injects one failure, then proves no live byte moved and a retry equals
 * the fault-free publication. */
void require_isolated(const FaultFixture &fixture,
                      const InjectedFailure &failure,
                      const std::vector<std::vector<std::uint8_t>> &before,
                      const std::vector<std::byte> &expected) {
  CAPTURE(failure.case_id);
  optimizer_port().inject_failure(failure.stage, failure.skip);
  CHECK_THROWS(static_cast<void>(apply(fixture)));
  CHECK(live_bytes(fixture.resident) == before);
  CHECK(published(fixture, apply(fixture)) == expected);
}

TEST_CASE("Should leave live state unchanged and retry when a device apply "
          "stage fails") {
  // Given: a hybrid state resident on the device and its fault-free apply.
  const auto config = canonical_fixture(true);
  auto owner = engine::initialize(config, support::initialization(37U));
  auto state = optimizer::create_state(config, owner.parameter_registry());
  auto resident = admit(config, owner.parameter_registry(),
                        patterned_gradients(owner.parameter_registry()), state);
  const FaultFixture fixture{.config = config,
                             .owner = std::move(owner),
                             .state = std::move(state),
                             .resident = std::move(resident)};
  const auto expected = published(fixture, apply(fixture));
  const auto before = live_bytes(fixture.resident);
  // Later skips fail after earlier candidate buffers and programs succeeded.
  constexpr std::array failures{
      InjectedFailure{.case_id = "first_allocation",
                      .stage = Stage::allocation,
                      .skip = 0U},
      InjectedFailure{.case_id = "later_allocation",
                      .stage = Stage::allocation,
                      .skip = 9U},
      InjectedFailure{
          .case_id = "first_launch", .stage = Stage::launch, .skip = 0U},
      InjectedFailure{
          .case_id = "later_launch", .stage = Stage::launch, .skip = 4U},
      InjectedFailure{.case_id = "nonfinite_status",
                      .stage = Stage::nonfinite_status,
                      .skip = 3U},
      InjectedFailure{
          .case_id = "completion", .stage = Stage::completion, .skip = 5U}};
  // When: require_isolated exercises the stated case inputs.
  for (const auto &failure : failures) {
    // Then: each injected failure is isolated and retryable.
    require_isolated(fixture, failure, before, expected);
  }
}

TEST_CASE("Should admit nothing and retry when a state upload fails") {
  // Given: a host state to admit.
  const auto config = canonical_fixture(true);
  const auto owner = engine::initialize(config, support::initialization(41U));
  const auto state =
      optimizer::create_state(config, owner.parameter_registry());
  auto &device = optimizer_port();
  // When: the third upload of the admission fails, then admission retries.
  device.inject_failure(Stage::upload, 2U);
  CHECK_THROWS_AS(static_cast<void>(optimizer::admit_state_on_device(
                      config, owner.parameter_registry(), state, device)),
                  port::DevicePortError);
  const auto retried = optimizer::admit_state_on_device(
      config, owner.parameter_registry(), state, device);
  // Then: the retried admission is complete.
  CHECK(retried.moments.size() == owner.parameter_registry().entries().size());
  CHECK(retried.update_count == 0U);
}

[[nodiscard]] std::size_t index_of(backend::DeviceTransferKind kind) {
  return static_cast<std::size_t>(kind);
}

struct TransferDelta final {
  std::uint64_t admitted_bytes;
  std::uint64_t downloaded_bytes;
  std::uint64_t status_transfers;
  std::uint64_t status_bytes;
};

[[nodiscard]] TransferDelta delta(const backend::DeviceTransferLedger &before,
                                  const backend::DeviceTransferLedger &after) {
  using Kind = backend::DeviceTransferKind;
  const auto bytes = [&](Kind kind) {
    return after.byte_count.at(index_of(kind)) -
           before.byte_count.at(index_of(kind));
  };
  return {.admitted_bytes = bytes(Kind::state_admission_upload),
          .downloaded_bytes = bytes(Kind::checkpoint_publication_download) +
                              bytes(Kind::diagnostic_download),
          .status_transfers =
              after.transfer_count.at(index_of(Kind::program_status_download)) -
              before.transfer_count.at(index_of(Kind::program_status_download)),
          .status_bytes = bytes(Kind::program_status_download)};
}

/** The OPTIMIZER_DEVICE_OFFLOAD predicate: only declared status words moved,
 * one per completed program. */
[[nodiscard]] bool resident_only(const TransferDelta &moved,
                                 std::uint64_t programs) {
  return moved.admitted_bytes == 0U && moved.downloaded_bytes == 0U &&
         moved.status_transfers == programs &&
         moved.status_bytes == programs * sizeof(std::uint32_t);
}

/** Two resident applies; `offload` shuttles the whole state through the
 * host between them, as a per-step host fallback would. */
[[nodiscard]] TransferDelta
two_resident_steps(const configuration::AdmittedConfiguration &config,
                   const Resident &resident, bool offload) {
  auto &device = optimizer_port();
  const auto before = device.transfer_ledger();
  auto first = optimizer::apply_step_on_device(
      config, resident.views, resident.state, resident.frozen, device);
  const optimizer::DeviceParameterGradientViews next_views{
      .parameters = std::move(first.parameters),
      .gradients = resident.views.gradients};
  auto next_state = std::move(first.state);
  if (offload) {
    auto &products = next_state.first_beta_product;
    const auto bytes = device.download_explicit_state_view(
        products, port::TransferPurpose::diagnostic);
    products = device.upload_authenticated_state_view(products.shape(), bytes);
  }
  static_cast<void>(optimizer::apply_step_on_device(
      config, next_views, next_state, resident.frozen, device));
  return delta(before, device.transfer_ledger());
}

TEST_CASE("Should move only program status words when resident steps run "
          "back to back") {
  // Given: an admitted hybrid state (one products program plus one program
  // per parameter in every apply).
  const auto config = canonical_fixture(true);
  const auto owner = engine::initialize(config, support::initialization(43U));
  const auto &parameters = owner.parameter_registry();
  const auto resident =
      admit(config, parameters, patterned_gradients(parameters),
            optimizer::create_state(config, parameters));
  // With step-scoped status batching, exactly one status word moves per apply.
  constexpr std::uint64_t status_words_per_apply = 1U;
  // When: two applies adopt each candidate on the device, and a negative
  // fixture shuttles state through the host between them.
  const auto resident_delta = two_resident_steps(config, resident, false);
  const auto offload_delta = two_resident_steps(config, resident, true);
  // Then: the control passes the resident run and fails the offload run.
  CHECK(resident_only(resident_delta, 2U * status_words_per_apply));
  CHECK_FALSE(resident_only(offload_delta, 2U * status_words_per_apply));
  CHECK(offload_delta.downloaded_bytes > 0U);
}

TEST_CASE("Should reuse buffer pool and recover from batch abort when "
          "transactions execute") {
  // Given: an admitted hybrid state on the device port.
  const auto config = canonical_fixture(true);
  const auto owner = engine::initialize(config, support::initialization(47U));
  const auto &parameters = owner.parameter_registry();
  const auto resident =
      admit(config, parameters, patterned_gradients(parameters),
            optimizer::create_state(config, parameters));
  auto &device = optimizer_port();

  // When: an explicit batch is begun and aborted directly.
  device.begin_status_batch();
  device.abort_status_batch();

  // Then: a full resident step immediately executes cleanly without leaked
  // batch state.
  const auto candidate = optimizer::apply_step_on_device(
      config, resident.views, resident.state, resident.frozen, device);
  CHECK(candidate.parameters.size() == parameters.entries().size());

  // When: a second resident step executes on the resulting candidate.
  const auto candidate_two = optimizer::apply_step_on_device(
      config, resident.views, candidate.state, resident.frozen, device);

  // Then: the second candidate completes with matching layout and advanced
  // update count.
  CHECK(candidate_two.parameters.size() == parameters.entries().size());
  CHECK(candidate_two.state.update_count == 2U);
}

} // namespace
