#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../../test/current_configuration_test_support.hpp"
#include "kamerton/configuration/initialization.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/kokkos/optimizer/persistence.hpp"
#include "kamerton/kokkos/optimizer/state.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"
#include "process_fixture_support.hpp"

namespace kamerton::kokkos::runner::train_sequence_support {
namespace artifacts = kamerton::artifacts;
namespace configuration = kamerton::configuration;
namespace engine = kamerton::kokkos::engine;
namespace fixture = kamerton::kokkos::runner::process_fixture;
namespace optimizer = kamerton::kokkos::optimizer;
namespace protocol = kamerton::contracts::protocol;
namespace wire = protocol::detail;

struct DeviceDownloadDelta final {
  std::uint64_t transfers = 0U;
  std::uint64_t bytes = 0U;
};

struct TransferProbeCounters final {
  std::atomic<std::uint64_t> transfers{0U};
  std::atomic<std::uint64_t> bytes{0U};
};

inline TransferProbeCounters &transfer_probe_counters() noexcept {
  static TransferProbeCounters counters;
  return counters;
}

inline void on_kokkos_deep_copy(Kokkos::Tools::SpaceHandle dst_space,
                                const char *, const void *,
                                Kokkos::Tools::SpaceHandle src_space,
                                const char *, const void *,
                                std::uint64_t size) {
  if (std::string_view(dst_space.name) == Kokkos::HostSpace::name() &&
      std::string_view(src_space.name) != Kokkos::HostSpace::name()) {
    auto &counters = transfer_probe_counters();
    counters.transfers.fetch_add(1U, std::memory_order_relaxed);
    counters.bytes.fetch_add(size, std::memory_order_relaxed);
  }
}

template <typename Operation>
inline DeviceDownloadDelta
measure_device_to_host_copies(Operation &&operation) {
  auto &counters = transfer_probe_counters();
  counters.transfers.store(0U, std::memory_order_relaxed);
  counters.bytes.store(0U, std::memory_order_relaxed);
  Kokkos::Tools::Experimental::set_begin_deep_copy_callback(
      on_kokkos_deep_copy);
  try {
    std::forward<Operation>(operation)();
  } catch (...) {
    Kokkos::Tools::Experimental::set_begin_deep_copy_callback(nullptr);
    throw;
  }
  Kokkos::Tools::Experimental::set_begin_deep_copy_callback(nullptr);
  return {
      .transfers = counters.transfers.load(std::memory_order_relaxed),
      .bytes = counters.bytes.load(std::memory_order_relaxed),
  };
}

inline constexpr std::array<std::string_view, 4U> next_state_roles{
    "next_parameters",
    "next_optimizer_state",
    "next_optimizer_state_tensorpack",
    "next_neuron_reset_ledger",
};

inline artifacts::ArtifactPayload
float_matrix_payload(std::string name, std::span<const float> values,
                     std::uint64_t width) {
  std::vector<std::byte> raw(values.size() * sizeof(float));
  std::size_t offset = 0U;
  for (const float value : values) {
    kamerton::tensorpack::serialization::write_unsigned(
        raw, offset, std::bit_cast<std::uint32_t>(value), sizeof(float));
  }
  const std::string role = name.ends_with("target") ? "target" : "input";
  const std::array records{kamerton::tensorpack::TensorRecord(
      role, kamerton::contracts::ElementDataType::binary32, {1U, width},
      std::move(raw))};
  return fixture::payload(
      std::move(name),
      kamerton::tensorpack::write_tensor_pack(
          records, {.maximum_file_bytes = 4096U,
                    .maximum_tensor_count = 1U,
                    .maximum_total_payload_bytes = values.size() * 4U}));
}

inline artifacts::ArtifactPayload
class_target_payload(std::string name, std::uint32_t class_index) {
  std::vector<std::byte> raw(sizeof(std::uint32_t));
  std::size_t offset = 0U;
  kamerton::tensorpack::serialization::write_unsigned(raw, offset, class_index,
                                                      sizeof(std::uint32_t));
  const std::array records{kamerton::tensorpack::TensorRecord(
      "target", kamerton::contracts::ElementDataType::unsigned32, {1U},
      std::move(raw))};
  return fixture::payload(std::move(name),
                          kamerton::tensorpack::write_tensor_pack(
                              records, {.maximum_file_bytes = 4096U,
                                        .maximum_tensor_count = 1U,
                                        .maximum_total_payload_bytes = 4U}));
}

inline std::string step_ordinal(std::size_t index) {
  const std::string digits = std::to_string(index);
  return std::string(8U - std::min<std::size_t>(digits.size(), 8U), '0') +
         digits;
}

struct InitialStateBundle final {
  wire::JsonValue config_json;
  kamerton::kokkos::configuration::AdmittedConfiguration admitted;
  std::vector<artifacts::ArtifactPayload> shared_inputs;
  std::array<artifacts::ArtifactPayload, 2U> pair_inputs;
  std::array<artifacts::ArtifactPayload, 2U> pair_targets;
};

inline std::pair<wire::JsonValue,
                 kamerton::kokkos::configuration::AdmittedConfiguration>
make_admitted_config(configuration::NumericDataType dtype,
                     configuration::OptimizerVariant variant,
                     configuration::LossIdentity loss) {
  const auto model =
      configuration::ModelConfiguration(2, 2, 2, 1, 2, true, 1.0e-6);
  const auto graph =
      configuration::test_support::graph_configuration(model, 1, loss, dtype);
  auto config_json =
      wire::parse_protocol_json(configuration::serialize_configuration(graph));
  fixture::replace(config_json, "execution_configuration",
                   fixture::execution(dtype));
  auto opt_json = fixture::json(
      R"({"beta_one":0.8999999761581421,"beta_two":0.9990000128746033,"learning_rate":0.009999999776482582,"optimizer_epsilon":9.99999993922529e-9,"optimizer_variant":"adamw32","variant_payload":{},"weight_decay":0.10000000149011612})");
  fixture::replace(
      opt_json, "optimizer_variant",
      {.storage = std::string(configuration::identifier(variant))});
  fixture::replace(config_json, "optimizer_configuration", std::move(opt_json));
  const auto config_bytes = wire::canonicalize_protocol_json(config_json);
  const auto admitted =
      configuration::validate_configuration(configuration::parse_configuration(
          config_bytes, config_bytes.size(),
          kamerton::cryptography::sha256_hex(config_bytes)));
  return {std::move(config_json), admitted};
}

inline InitialStateBundle make_bundle(configuration::NumericDataType dtype,
                                      configuration::OptimizerVariant variant,
                                      configuration::LossIdentity loss) {
  auto [config_json, admitted] = make_admitted_config(dtype, variant, loss);
  const auto init_input = configuration::test_support::initialization(37U);
  auto owner = engine::initialize(admitted, init_input);
  const auto params_dump = engine::dump_state(owner);
  const auto state = optimizer::create_state(
      admitted.model_configuration(), *admitted.optimizer_configuration(),
      owner.parameter_registry());
  const auto init_pack = optimizer::dump_checkpoint(
      admitted, owner.parameter_registry(), state,
      optimizer::NeuronResetLedgerState::root(
          "0000000000000000000000000000000000000000000000000000000000000000"));
  const auto init_record = configuration::make_initialization_record(
      admitted.model_configuration(), init_input,
      configuration::InitializationTensorReference(
          configuration::InitializationTensorRole::parameters,
          "initial.parameters", params_dump.artifact().byte_count(),
          params_dump.artifact().sha256()),
      owner.parameter_generation_identity().value(),
      configuration::InitializationTensorReference(
          configuration::InitializationTensorRole::optimizer_state,
          "initial.optimizer", init_pack.state_tensorpack_bytes.size(),
          kamerton::cryptography::sha256_hex(
              init_pack.state_tensorpack_bytes)));
  const auto ledger =
      optimizer::NeuronResetLedgerState::root(init_record.sha256());
  auto checkpoint = optimizer::dump_checkpoint(
      admitted, owner.parameter_registry(), state, ledger);
  const std::vector<std::byte> init_record_bytes(
      init_record.canonical_bytes().begin(),
      init_record.canonical_bytes().end());
  const std::vector<std::byte> params_bytes(params_dump.bytes().begin(),
                                            params_dump.bytes().end());
  std::vector<artifacts::ArtifactPayload> shared{
      fixture::payload("parameters", params_bytes),
      fixture::payload("optimizer_state",
                       std::move(checkpoint.descriptor_bytes)),
      fixture::payload("optimizer_state_tensorpack",
                       std::move(checkpoint.state_tensorpack_bytes)),
      fixture::payload(
          "neuron_reset_ledger",
          std::move(checkpoint.neuron_reset_generation_ledger_bytes)),
      fixture::payload("initialization_record", init_record_bytes),
      fixture::control("freeze_selection", R"({"frozen_cohort_ordinals":[]})"),
  };
  const std::array<float, 2U> in0{0.75F, -0.25F};
  const std::array<float, 2U> in1{-0.5F, 0.375F};
  const std::array<float, 2U> t0{0.25F, -0.75F};
  const std::array<float, 2U> t1{-0.125F, 0.5F};
  const bool ce = loss == configuration::LossIdentity::softmax_cross_entropy;
  return {
      .config_json = std::move(config_json),
      .admitted = admitted,
      .shared_inputs = std::move(shared),
      .pair_inputs = {float_matrix_payload("step_00000000_input", in0, 2U),
                      float_matrix_payload("step_00000001_input", in1, 2U)},
      .pair_targets = {ce ? class_target_payload("step_00000000_target", 0U)
                          : float_matrix_payload("step_00000000_target", t0,
                                                 2U),
                       ce ? class_target_payload("step_00000001_target", 1U)
                          : float_matrix_payload("step_00000001_target", t1,
                                                 2U)},
  };
}

struct BoundRequest final {
  protocol::RunnerRequest request;
  std::vector<std::byte> canonical_bytes;
  std::vector<artifacts::ArtifactPayload> inputs;
};

struct CyclicRequestCounts final {
  std::uint32_t step_limit;
  std::size_t pair_count = 2U;
};

struct UnrolledRequestCounts final {
  std::size_t total_steps;
  std::size_t pair_count = 2U;
};

inline BoundRequest
bind_train_request(const InitialStateBundle &bundle,
                   configuration::NumericDataType dtype,
                   std::vector<artifacts::ArtifactPayload> payloads) {
  auto doc = fixture::json(
      R"({"allow_substitution":false,"configuration":{},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[],"inputs":[],"output_directory":"outputs","request_id":"kokkos_cyclic_device","requested_execution":{},"verb":"train"})");
  fixture::replace(doc, "configuration", bundle.config_json);
  fixture::replace(doc, "requested_execution", fixture::execution(dtype));
  fixture::replace(doc, "inputs",
                   {.storage = fixture::input_reference_rows(payloads)});
  fixture::replace(
      doc, "expected_outputs",
      {.storage = fixture::expected_output_rows(next_state_roles)});
  auto canonical_bytes = wire::canonicalize_protocol_json(doc);
  const auto req = protocol::parse_request(canonical_bytes);
  std::vector<artifacts::ArtifactPayload> bound;
  bound.reserve(payloads.size());
  for (std::size_t index = 0U; index < payloads.size(); ++index) {
    bound.emplace_back(req.inputs()[index],
                       std::vector<std::byte>(payloads[index].bytes().begin(),
                                              payloads[index].bytes().end()));
  }
  return {
      .request = req,
      .canonical_bytes = std::move(canonical_bytes),
      .inputs = std::move(bound),
  };
}

inline BoundRequest make_cyclic_request(const InitialStateBundle &bundle,
                                        configuration::NumericDataType dtype,
                                        CyclicRequestCounts counts) {
  auto payloads = bundle.shared_inputs;
  payloads.push_back(fixture::control(
      "train_sequence_control",
      R"({"schema":"kamerton.train-sequence-control/v1","step_count":)" +
          std::to_string(counts.step_limit) + "}"));
  for (std::size_t idx = 0U; idx < counts.pair_count; ++idx) {
    payloads.push_back(bundle.pair_inputs[idx]);
    payloads.push_back(bundle.pair_targets[idx]);
  }
  return bind_train_request(bundle, dtype, std::move(payloads));
}

inline BoundRequest make_unrolled_request(const InitialStateBundle &bundle,
                                          configuration::NumericDataType dtype,
                                          UnrolledRequestCounts counts) {
  auto payloads = bundle.shared_inputs;
  for (std::size_t step = 0U; step < counts.total_steps; ++step) {
    const std::string ord = step_ordinal(step);
    payloads.push_back(
        fixture::renamed(bundle.pair_inputs[step % counts.pair_count],
                         "step_" + ord + "_input"));
    payloads.push_back(
        fixture::renamed(bundle.pair_targets[step % counts.pair_count],
                         "step_" + ord + "_target"));
  }
  return bind_train_request(bundle, dtype, std::move(payloads));
}

} // namespace kamerton::kokkos::runner::train_sequence_support
