#include "doctest/doctest.h"

#include "../../../source/backend/hip_device/hip_device_executor.hpp"
#include "../../../source/backend/optimizer_device/optimizer_device_port.hpp"
#include "../../../source/optimizer/device/device_reset.hpp"
#include "../../../source/runner/reset/reset_internal.hpp"
#include "../../optimizer/optimizer_state_test_support.hpp"
#include "../training/train_device_test_support.hpp"
#include "kamerton/hip/engine/state.hpp"

namespace {
namespace support = kamerton::hip::optimizer::optimizer_state_test_support;
namespace optimizer = kamerton::hip::optimizer;
namespace engine = kamerton::hip::engine;
namespace configuration = kamerton::configuration;
namespace backend = kamerton::hip::backend;
namespace runner = kamerton::hip::runner;
namespace port = optimizer::device_port;

/** Delegate every operation to the real HIP port; arm its existing fault
 * injection only on the selected reset unit, never synthesize a receipt. */
class ResetFailurePort final : public port::OptimizerDevicePort {
public:
  ResetFailurePort(backend::HipOptimizerDevicePort &device,
                   port::ProgramIdentity program,
                   std::optional<backend::DevicePortFailureStage> stage,
                   std::uint32_t skip, std::size_t prior_programs)
      : device_(device), program_(program), stage_(stage), skip_(skip),
        prior_programs_(prior_programs) {}

  port::DeviceView materialize_fresh_uniform_view(const port::ViewShape &shape,
                                                  std::uint32_t bits) override {
    return device_.materialize_fresh_uniform_view(shape, bits);
  }
  port::DeviceView
  upload_authenticated_state_view(const port::ViewShape &shape,
                                  std::span<const std::byte> bytes) override {
    ++uploads_;
    last_upload_shape_ = shape;
    if (stage_ == backend::DevicePortFailureStage::upload &&
        uploads_ == failure_upload) {
      triggered = true;
      selected_input_upload = uploads_;
      selected_input_shape = shape;
      selected_prior_programs = completed_programs_;
      device_.inject_failure(backend::DevicePortFailureStage::upload);
    }
    return device_.upload_authenticated_state_view(shape, bytes);
  }
  port::ProgramReceipt
  execute_optimizer_program(const port::ProgramRequest &request) override {
    if (!triggered && request.program == program_) {
      if (prior_programs_ == 0U) {
        triggered = true;
        selected_input_upload = uploads_;
        selected_input_shape = last_upload_shape_;
        selected_prior_programs = completed_programs_;
        if (stage_.has_value() &&
            *stage_ != backend::DevicePortFailureStage::upload) {
          device_.inject_failure(*stage_, skip_);
        }
      } else {
        --prior_programs_;
      }
    }
    auto receipt = device_.execute_optimizer_program(request);
    ++completed_programs_;
    return receipt;
  }
  std::vector<std::byte>
  download_explicit_state_view(const port::DeviceView &view,
                               port::TransferPurpose purpose) override {
    return device_.download_explicit_state_view(view, purpose);
  }

  bool triggered = false;
  std::size_t failure_upload = 0U;
  std::size_t selected_input_upload = 0U;
  std::size_t selected_prior_programs = 0U;
  port::ViewShape selected_input_shape{};

private:
  backend::HipOptimizerDevicePort &device_;
  port::ProgramIdentity program_;
  std::optional<backend::DevicePortFailureStage> stage_;
  std::uint32_t skip_;
  std::size_t prior_programs_;
  std::size_t uploads_ = 0U;
  std::size_t completed_programs_ = 0U;
  port::ViewShape last_upload_shape_{};
};

configuration::AdmittedConfiguration
reset_configuration(configuration::OptimizerVariant variant,
                    bool eligible_projection) {
  const auto base = support::training_configuration(variant, true);
  const auto bytes = configuration::serialize_configuration(base);
  std::string payload;
  for (const auto byte : bytes) {
    payload.push_back(static_cast<char>(std::to_integer<unsigned char>(byte)));
  }
  support::support::replace_once(payload, "\"intermediate_width\":1",
                                 eligible_projection
                                     ? "\"intermediate_width\":64"
                                     : "\"intermediate_width\":32");
  return support::support::admit_payload(payload);
}

void require_same_reset(
    const configuration::AdmittedConfiguration &admitted_configuration,
    const optimizer::OptimizerResetCandidate &host,
    const optimizer::OptimizerResetCandidate &device) {
  CHECK(host.parameter_registry().fingerprint_sha256() ==
        device.parameter_registry().fingerprint_sha256());
  CHECK(host.parameter_registry().generation_identity() ==
        device.parameter_registry().generation_identity());
  CHECK(std::ranges::equal(host.event_payload(), device.event_payload()));
  CHECK(std::ranges::equal(host.generation_ledger_payload(),
                           device.generation_ledger_payload()));
  const auto expected =
      optimizer::dump_state(admitted_configuration, host.parameter_registry(),
                            host.state_and_ledger());
  const auto actual =
      optimizer::dump_state(admitted_configuration, device.parameter_registry(),
                            device.state_and_ledger());
  CHECK(std::ranges::equal(expected.payloads().descriptor_bytes(),
                           actual.payloads().descriptor_bytes()));
  CHECK(std::ranges::equal(expected.payloads().state_tensorpack_bytes(),
                           actual.payloads().state_tensorpack_bytes()));
}

/** Target a selected block-zero up row rather than an unrelated input
 * projection which happens to use the same reset program. */
std::pair<std::size_t, std::size_t>
selected_program_occurrence(const optimizer::OptimizerResetCandidate &candidate,
                            port::ProgramIdentity program) {
  if (program == port::ProgramIdentity::reset_cohort_products) {
    return {0U, 0U};
  }
  const bool q8 = program == port::ProgramIdentity::reset_hybrid_q8_parameter;
  constexpr std::string_view target = "blocks.00000000.up_projection.weight";
  std::size_t prior = 0U;
  const auto entries = candidate.parameter_registry().entries();
  const auto moments = candidate.optimizer_state().parameter_states();
  for (std::size_t index = 0U; index < entries.size(); ++index) {
    if (entries[index].canonical_name() == target) {
      REQUIRE(std::holds_alternative<optimizer::Q8MomentStorage>(
                  moments[index].first_moment()) == q8);
      return {prior, 1U + index};
    }
    if (std::holds_alternative<optimizer::Q8MomentStorage>(
            moments[index].first_moment()) == q8) {
      ++prior;
    }
  }
  throw std::runtime_error("selected reset program fixture is absent");
}

template <typename Reset>
void require_reset_failure(Reset reset, ResetFailurePort &failing,
                           backend::DevicePortFailureStage stage) {
  using Stage = backend::DevicePortFailureStage;
  if (stage == Stage::nonfinite_status) {
    try {
      static_cast<void>(reset(failing));
      FAIL("nonfinite reset receipt escaped");
    } catch (const optimizer::OptimizerError &error) {
      CHECK(error.code() == optimizer::OptimizerErrorCode::nonfinite_value);
    }
  } else {
    try {
      static_cast<void>(reset(failing));
      FAIL("failed reset program escaped");
    } catch (const port::DevicePortError &error) {
      const auto expected_code =
          stage == Stage::allocation
              ? port::DevicePortErrorCode::allocation_failed
          : stage == Stage::upload ? port::DevicePortErrorCode::transfer_failed
          : stage == Stage::launch
              ? port::DevicePortErrorCode::launch_failed
              : port::DevicePortErrorCode::completion_failed;
      CHECK(error.code() == expected_code);
    }
  }
}

template <typename Reset, typename CheckSource>
void require_reset_failure_matrix(
    const configuration::AdmittedConfiguration &configuration,
    const optimizer::OptimizerResetCandidate &expected,
    backend::HipOptimizerDevicePort &device, Reset reset,
    CheckSource check_source, bool selected_q8) {
  using Stage = backend::DevicePortFailureStage;
  struct Failure final {
    std::string_view case_id;
    Stage stage;
    std::uint32_t skip;
  };
  constexpr std::array failures{
      Failure{"allocation", Stage::allocation, 0U},
      Failure{"later_allocation", Stage::allocation, 1U},
      Failure{"input_upload", Stage::upload, 0U},
      Failure{"launch", Stage::launch, 0U},
      Failure{"nonfinite", Stage::nonfinite_status, 0U},
      Failure{"completion", Stage::completion, 0U}};
  for (const auto program :
       {port::ProgramIdentity::reset_cohort_products,
        port::ProgramIdentity::reset_binary32_moment_parameter,
        port::ProgramIdentity::reset_hybrid_q8_parameter}) {
    if ((program == port::ProgramIdentity::reset_hybrid_q8_parameter &&
         !selected_q8) ||
        (program == port::ProgramIdentity::reset_binary32_moment_parameter &&
         selected_q8)) {
      continue;
    }
    CAPTURE(static_cast<unsigned>(program));
    // Observe the last actual input upload before the selected unit on a
    // successful reset. It is the selected mask, after state admission and
    // (for parameter units) earlier candidate programs/material uploads.
    const auto [occurrence, expected_prefix] =
        selected_program_occurrence(expected, program);
    ResetFailurePort observed(device, program, std::nullopt, 0U, occurrence);
    require_same_reset(configuration, expected, reset(observed));
    REQUIRE(observed.triggered);
    REQUIRE(observed.selected_prior_programs == expected_prefix);
    REQUIRE(observed.selected_input_upload > 1U);
    REQUIRE(observed.selected_input_shape.element ==
            port::StorageElement::unsigned8);
    for (const auto &failure : failures) {
      CAPTURE(failure.case_id);
      ResetFailurePort failing(device, program, failure.stage, failure.skip,
                               occurrence);
      failing.failure_upload = observed.selected_input_upload;
      require_reset_failure(reset, failing, failure.stage);
      REQUIRE(failing.triggered);
      if (failure.stage == Stage::upload) {
        CHECK(failing.selected_input_upload == observed.selected_input_upload);
        CHECK(failing.selected_input_shape == observed.selected_input_shape);
        CHECK(failing.selected_prior_programs == expected_prefix);
      }
      check_source();
      require_same_reset(configuration, expected, reset(device));
    }
  }
}

TEST_CASE("Should preserve reset state and history across host and device when "
          "aged AdamW32 or eligible q8 cohorts reset twice") {
  // Given: updated FP32 states with selected binary32 rows under both
  // optimizers and genuinely q8-eligible selected rows under hybrid.
  for (const auto [variant, eligible_projection] :
       {std::pair{configuration::OptimizerVariant::adamw32, true},
        std::pair{configuration::OptimizerVariant::hybrid_blockwise_adamw8bit,
                  false},
        std::pair{configuration::OptimizerVariant::hybrid_blockwise_adamw8bit,
                  true}}) {
    CAPTURE(configuration::identifier(variant));
    CAPTURE(eligible_projection);
    const bool selected_q8 =
        eligible_projection &&
        variant == configuration::OptimizerVariant::hybrid_blockwise_adamw8bit;
    const auto admitted_configuration =
        reset_configuration(variant, eligible_projection);
    const auto input = support::support::initialization(14U);
    auto initialized = engine::initialize(admitted_configuration, input);
    const auto lineage = support::initialization_record(admitted_configuration,
                                                        input, initialized);
    const auto gradient = support::wide_gradients_for(initialized);
    backend::HipDeviceExecutor executor;
    auto &port = executor.optimizer_device_port();
    const auto updated =
        runner::train_step_test_support::apply_device_optimizer_step(
            admitted_configuration, support::step_content(),
            initialized.parameter_registry(), gradient,
            optimizer::create_state(admitted_configuration,
                                    initialized.parameter_registry()),
            optimizer::OptimizerFreezeSelection({}), port);
    const auto *parameters = &updated.parameter_registry();
    std::optional<optimizer::OptimizerResetCandidate> previous;
    optimizer::OptimizerStateAndLedger current(
        updated.optimizer_state(),
        optimizer::NeuronResetGenerationLedger::root(lineage.sha256()));
    for (std::uint32_t generation = 1U; generation <= 2U; ++generation) {
      const auto prior =
          optimizer::dump_state(admitted_configuration, *parameters, current);
      const auto request = support::reset_request(
          admitted_configuration, *parameters, prior, lineage,
          {optimizer::OptimizerResetCoordinate{.block_number = 0U,
                                               .intermediate_index = 2U}});
      const runner::detail::EngineResetMaterial material(
          admitted_configuration, lineage,
          parameters->generation_identity().value());
      const auto programs = port.program_executions();
      // When: identical authenticated reset authority reaches both
      // implementations.
      const auto host =
          optimizer::reset_state(admitted_configuration, lineage, *parameters,
                                 current, request, material);
      auto device = optimizer::reset_state_on_device(
          admitted_configuration, lineage, *parameters, current, request,
          material, port);
      // Then: actual device programs produce exact state, event, and reset
      // history.
      CHECK(port.program_executions() ==
            programs + 1U + parameters->entries().size());
      require_same_reset(admitted_configuration, host, device);
      CHECK(device.optimizer_state().cohort_ages().update_count() == 1U);
      CHECK(device.event()
                .selected_slices()
                .front()
                .selection()
                .neuron_reset_generation == generation);
      if (selected_q8) {
        const auto &moments =
            device.optimizer_state().parameter_states()[2U].first_moment();
        REQUIRE(std::holds_alternative<optimizer::Q8MomentStorage>(moments));
        CHECK(std::get<optimizer::Q8MomentStorage>(moments)
                  .moment_code()
                  .size() >= 4096U);
      }
      // Every added unit must isolate failure and retry the identical input.
      const auto parameter_bytes = engine::dump_state(
          admitted_configuration.model_configuration(), *parameters);
      require_reset_failure_matrix(
          admitted_configuration, device, port,
          [&](optimizer::device_port::OptimizerDevicePort &selected) {
            return optimizer::reset_state_on_device(
                admitted_configuration, lineage, *parameters, current, request,
                material, selected);
          },
          [&] {
            const auto retained = optimizer::dump_state(admitted_configuration,
                                                        *parameters, current);
            CHECK(std::ranges::equal(
                prior.payloads().state_tensorpack_bytes(),
                retained.payloads().state_tensorpack_bytes()));
            CHECK(std::ranges::equal(prior.payloads().descriptor_bytes(),
                                     retained.payloads().descriptor_bytes()));
            CHECK(std::ranges::equal(
                prior.payloads().neuron_reset_generation_ledger_bytes(),
                retained.payloads().neuron_reset_generation_ledger_bytes()));
            const auto retained_parameters = engine::dump_state(
                admitted_configuration.model_configuration(), *parameters);
            CHECK(std::ranges::equal(parameter_bytes.bytes(),
                                     retained_parameters.bytes()));
          },
          selected_q8);
      previous.emplace(std::move(device));
      parameters = &previous->parameter_registry();
      current = previous->state_and_ledger();
    }
  }
}

} // namespace
