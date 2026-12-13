#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "completed_reset_initialization_test_support.hpp"
#include "diagnostics_test_support.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/diagnostics/completed_reset.hpp"

namespace kamerton::diagnostics::completed_reset_test_support {

inline constexpr std::string_view post_generation_identity =
    "9999999999999999999999999999999999999999999999999999999999999999";

inline constexpr std::string_view action_identity =
    "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
enum class Mutation : std::uint8_t {
  none,
  invalid_parameter_payload,
  changed_untouched_parameter,
  mismatched_selected_material,
  nonzero_selected_moment,
  wrong_cohort_value,
  wrong_action_identity,
};

[[nodiscard]] inline std::vector<std::byte>
little_endian_bytes(std::span<const std::uint32_t> bits) {
  std::vector<std::byte> bytes;
  bytes.reserve(bits.size() * 4U);
  for (const std::uint32_t word : bits) {
    for (std::size_t index = 0U; index < 4U; ++index) {
      bytes.push_back(static_cast<std::byte>((word >> (index * 8U)) & 0xffU));
    }
  }
  return bytes;
}

[[nodiscard]] inline CompletedResetBinary32Payload
binary32(std::vector<std::uint32_t> bits) {
  const auto bytes = little_endian_bytes(bits);
  return CompletedResetBinary32Payload(std::move(bits),
                                       cryptography::sha256_hex(bytes));
}

[[nodiscard]] inline CompletedResetBytePayload
byte_payload(std::vector<std::byte> bytes) {
  const std::string identity = cryptography::sha256_hex(bytes);
  return CompletedResetBytePayload(std::move(bytes), identity);
}

[[nodiscard]] inline CompletedResetMomentSnapshot
binary32_moment(std::vector<std::uint32_t> bits) {
  return CompletedResetMomentSnapshot("binary32", binary32(std::move(bits)),
                                      std::nullopt, std::nullopt);
}

[[nodiscard]] inline CompletedResetMomentSnapshot
q8_moment(std::size_t element_count, std::byte code) {
  const std::size_t scale_count = (element_count + 255U) / 256U;
  return CompletedResetMomentSnapshot(
      "blockwise_q8", std::nullopt,
      byte_payload(std::vector<std::byte>(element_count, code)),
      binary32(std::vector<std::uint32_t>(scale_count, 0x3f80'0000U)));
}

using test_support::OneCoordinatePolicy;

[[nodiscard]] inline DiagnosticResetPlan
make_reset_plan(const configuration::AdmittedConfiguration &configuration) {
  const test_support::IdentityOnlyEngineSnapshot engine(configuration);
  const auto inspection = inspect(configuration, engine);
  const OneCoordinatePolicy policy;
  return propose_reset_plan(inspection, policy);
}

[[nodiscard]] inline bool
is_selected_role(configuration::GraphParameterRole role) {
  return role ==
             configuration::GraphParameterRole::block_up_projection_weight ||
         role ==
             configuration::GraphParameterRole::block_gate_projection_weight ||
         role ==
             configuration::GraphParameterRole::block_down_projection_weight;
}

[[nodiscard]] inline std::uint32_t
material_value(configuration::GraphParameterRole role) {
  if (role == configuration::GraphParameterRole::block_up_projection_weight) {
    return 0x4000'0000U;
  }
  if (role == configuration::GraphParameterRole::block_gate_projection_weight) {
    return 0x4040'0000U;
  }
  return 0x4080'0000U;
}

[[nodiscard]] inline std::vector<std::uint32_t>
parameter_bits(std::size_t extent, bool after,
               configuration::GraphParameterRole role) {
  std::vector<std::uint32_t> result(extent, 0x3f80'0000U);
  if (after && is_selected_role(role)) {
    std::ranges::fill(result, material_value(role));
  }
  return result;
}

[[nodiscard]] inline std::vector<std::uint32_t>
moment_bits(std::size_t extent, std::uint32_t initial, bool after,
            configuration::GraphParameterRole role) {
  std::vector<std::uint32_t> result(extent, initial);
  if (after && is_selected_role(role)) {
    std::ranges::fill(result, 0U);
  }
  return result;
}

inline void mutate_untouched_parameter(std::vector<std::uint32_t> &bits,
                                       bool after, Mutation mutation,
                                       std::uint64_t ordinal) {
  if (after && mutation == Mutation::changed_untouched_parameter &&
      ordinal == 0U) {
    bits[0] = 0x4000'0000U;
  }
}

inline void mutate_selected_parameter(std::vector<std::uint32_t> &bits,
                                      bool after, Mutation mutation,
                                      configuration::GraphParameterRole role) {
  if (after && mutation == Mutation::mismatched_selected_material &&
      role == configuration::GraphParameterRole::block_up_projection_weight) {
    bits[0] = 0x40a0'0000U;
  }
}

inline void mutate_selected_moment(std::vector<std::uint32_t> &bits, bool after,
                                   Mutation mutation,
                                   configuration::GraphParameterRole role) {
  if (after && mutation == Mutation::nonzero_selected_moment &&
      role == configuration::GraphParameterRole::block_up_projection_weight) {
    bits[0] = 0x3f00'0000U;
  }
}

[[nodiscard]] inline CompletedResetBinary32Payload
parameter_payload(std::vector<std::uint32_t> bits, bool after,
                  Mutation mutation, std::uint64_t ordinal) {
  if (after && mutation == Mutation::invalid_parameter_payload &&
      ordinal == 0U) {
    return CompletedResetBinary32Payload(
        std::move(bits), std::string(test_support::engine_identity));
  }
  return binary32(std::move(bits));
}

[[nodiscard]] inline bool
uses_q8(const configuration::AdmittedConfiguration &configuration,
        const configuration::ParameterShapeDescriptor &descriptor,
        std::size_t extent) {
  return configuration.optimizer_configuration()->optimizer_variant() ==
             configuration::OptimizerVariant::hybrid_blockwise_adamw8bit &&
         descriptor.kind() == configuration::ParameterKind::matrix_weight &&
         extent >= 4096U;
}

[[nodiscard]] inline CompletedResetMomentSnapshot
moment(bool use_q8, std::size_t extent, std::byte code,
       std::vector<std::uint32_t> bits, bool selected_after) {
  return use_q8 ? q8_moment(extent, selected_after ? std::byte{0U} : code)
                : binary32_moment(std::move(bits));
}

[[nodiscard]] inline std::vector<CompletedResetParameterSnapshot>
parameters(const configuration::AdmittedConfiguration &configuration,
           bool after, Mutation mutation) {
  const auto plan =
      configuration::plan_parameter_shapes(configuration.model_configuration());
  std::vector<CompletedResetParameterSnapshot> result;
  result.reserve(static_cast<std::size_t>(plan.size()));
  for (std::uint64_t ordinal = 0U; ordinal < plan.size(); ++ordinal) {
    const auto descriptor = plan.at(ordinal);
    const auto extent =
        static_cast<std::size_t>(descriptor.shape().checked_element_count());
    auto values = parameter_bits(extent, after, descriptor.graph_role());
    auto first_bits =
        moment_bits(extent, 0x3f00'0000U, after, descriptor.graph_role());
    auto second_bits =
        moment_bits(extent, 0x3e80'0000U, after, descriptor.graph_role());
    mutate_untouched_parameter(values, after, mutation, ordinal);
    mutate_selected_parameter(values, after, mutation, descriptor.graph_role());
    mutate_selected_moment(first_bits, after, mutation,
                           descriptor.graph_role());
    auto parameter =
        parameter_payload(std::move(values), after, mutation, ordinal);
    const bool q8 = uses_q8(configuration, descriptor, extent);
    const bool selected_after =
        after && is_selected_role(descriptor.graph_role());
    auto first = moment(q8, extent, std::byte{0x21}, std::move(first_bits),
                        selected_after);
    auto second = moment(q8, extent, std::byte{0x42}, std::move(second_bits),
                         selected_after);
    result.emplace_back(
        descriptor.name().canonical_name(),
        std::vector<std::uint64_t>(descriptor.shape().dimensions().begin(),
                                   descriptor.shape().dimensions().end()),
        std::move(parameter), std::move(first), std::move(second));
  }
  return result;
}

[[nodiscard]] inline CompletedResetCohortSnapshot
cohorts(const configuration::AdmittedConfiguration &configuration, bool after,
        Mutation mutation) {
  const auto model = static_cast<std::size_t>(
      configuration.model_configuration().model_width());
  const auto intermediate = static_cast<std::size_t>(
      configuration.model_configuration().intermediate_width());
  const auto output = static_cast<std::size_t>(
      configuration.model_configuration().output_width());
  const auto blocks = static_cast<std::size_t>(
      configuration.model_configuration().block_count());
  const std::size_t cohort_count =
      (2U * model) + blocks * (model + intermediate) + output;
  const std::size_t selected_cohort = 2U * model;
  std::vector<std::uint32_t> first(cohort_count, 0x3f00'0000U);
  std::vector<std::uint32_t> second(cohort_count, 0x3e80'0000U);
  if (after) {
    first[selected_cohort] = 0x3f80'0000U;
    second[selected_cohort] = 0x3f80'0000U;
  }
  if (after && mutation == Mutation::wrong_cohort_value) {
    first[selected_cohort] = 0x3f00'0000U;
  }
  return CompletedResetCohortSnapshot(binary32(std::move(first)),
                                      binary32(std::move(second)), 7U);
}

[[nodiscard]] inline CompletedResetLedgerSnapshot
ledger(const configuration::AdmittedConfiguration &configuration, bool after,
       std::string_view initialization_identity = {}) {
  std::vector<CompletedResetLedgerEntrySnapshot> entries;
  if (after) {
    entries.emplace_back(0U, 0U, 1U);
  }
  return CompletedResetLedgerSnapshot(
      initialization_identity.empty() ? initialization(configuration).sha256()
                                      : std::string(initialization_identity),
      std::move(entries),
      byte_payload({after ? std::byte{0x11} : std::byte{0x10}}));
}

[[nodiscard]] inline CompletedResetEventSliceSnapshot
event_slice(std::size_t model_width = 1U) {
  const std::vector<std::uint32_t> up(model_width, 0x4000'0000U);
  const std::vector<std::uint32_t> gate(model_width, 0x4040'0000U);
  const std::vector<std::uint32_t> down(model_width, 0x4080'0000U);
  return CompletedResetEventSliceSnapshot(
      0U, 0U, static_cast<std::uint64_t>(2U * model_width), 1U,
      cryptography::sha256_hex(little_endian_bytes(up)),
      cryptography::sha256_hex(little_endian_bytes(gate)),
      cryptography::sha256_hex(little_endian_bytes(down)));
}

[[nodiscard]] inline CompletedResetEventSnapshot
event(const configuration::AdmittedConfiguration &configuration,
      const CompletedResetLedgerSnapshot &before_ledger,
      const CompletedResetLedgerSnapshot &after_ledger, Mutation mutation) {
  const auto model_width = static_cast<std::size_t>(
      configuration.model_configuration().model_width());
  CompletedResetEventFields fields{
      mutation == Mutation::wrong_action_identity
          ? std::string(test_support::engine_identity)
          : std::string(action_identity),
      before_ledger.initialization_identity_sha256(),
      std::string(test_support::policy_identity),
      std::string(parameter_seed),
      std::string(configuration::identifier(
          configuration.optimizer_configuration()->optimizer_variant())),
      std::string(test_support::generation_identity),
      std::string(post_generation_identity),
      before_ledger.canonical_payload().sha256(),
      after_ledger.canonical_payload().sha256(),
  };
  return CompletedResetEventSnapshot(
      std::move(fields), {event_slice(model_width)},
      byte_payload({std::byte{0x52}, std::byte{0x45}}));
}

[[nodiscard]] inline CompletedResetStateSnapshot
state(const configuration::AdmittedConfiguration &configuration, bool after,
      Mutation mutation = Mutation::none,
      std::string_view initialization_identity = {}) {
  const auto before_ledger =
      ledger(configuration, false, initialization_identity);
  auto current_ledger = ledger(configuration, after, initialization_identity);
  std::optional<CompletedResetEventSnapshot> reset_event;
  if (after) {
    reset_event = event(configuration, before_ledger, current_ledger, mutation);
  }
  return CompletedResetStateSnapshot(
      CompletedResetStateFields{
          std::string(CompletedResetStateSnapshot::schema_id),
          configuration.configuration_sha256(),
          after ? std::string(post_generation_identity)
                : std::string(test_support::generation_identity),
          std::string(configuration::identifier(
              configuration.optimizer_configuration()->optimizer_variant())),
      },
      parameters(configuration, after, mutation),
      cohorts(configuration, after, mutation), std::move(current_ledger),
      std::move(reset_event));
}

[[nodiscard]] inline std::vector<CompletedResetMaterialSlice>
material(std::size_t model_width) {
  const auto selection = event_slice(model_width);
  auto up = binary32(std::vector<std::uint32_t>(model_width, 0x4000'0000U));
  auto gate = binary32(std::vector<std::uint32_t>(model_width, 0x4040'0000U));
  auto down = binary32(std::vector<std::uint32_t>(model_width, 0x4080'0000U));
  return {CompletedResetMaterialSlice(
      selection, std::move(up), std::move(gate), std::move(down),
      selection.up_projection_row_sha256(),
      selection.gate_projection_row_sha256(),
      selection.down_projection_column_sha256())};
}

class SnapshotSource final : public CompletedResetSnapshotSource {
public:
  explicit SnapshotSource(std::optional<CompletedResetStateSnapshot> snapshot)
      : snapshot_(std::move(snapshot)) {}

  [[nodiscard]] std::optional<CompletedResetStateSnapshot>
  capture_authenticated() const override {
    ++capture_count_;
    return snapshot_;
  }
  [[nodiscard]] std::size_t capture_count() const noexcept {
    return capture_count_;
  }

private:
  std::optional<CompletedResetStateSnapshot> snapshot_;
  mutable std::size_t capture_count_ = 0U;
};

class MaterialReplay final : public CompletedResetMaterialReplay {
public:
  explicit MaterialReplay(
      const configuration::AdmittedConfiguration &configuration)
      : configuration_sha256_(configuration.configuration_sha256()),
        initialization_identity_(initialization(configuration).sha256()),
        model_width_(static_cast<std::size_t>(
            configuration.model_configuration().model_width())) {}

  [[nodiscard]] std::optional<std::vector<CompletedResetMaterialSlice>>
  replay(const CompletedResetMaterialReplayRequest &request) const override {
    ++call_count_;
    bindings_match_ =
        request.configuration_sha256() == configuration_sha256_ &&
        request.current_parameter_generation_id() ==
            test_support::generation_identity &&
        request.parameter_seed() == parameter_seed &&
        request.initialization_identity_sha256() == initialization_identity_ &&
        request.selected_slices().size() == 1U &&
        request.selected_slices()[0] == event_slice(model_width_);
    return available_ ? std::optional(material(model_width_)) : std::nullopt;
  }

  void set_available(bool value) noexcept { available_ = value; }
  [[nodiscard]] std::size_t call_count() const noexcept { return call_count_; }
  [[nodiscard]] bool bindings_match() const noexcept { return bindings_match_; }

private:
  std::string configuration_sha256_;
  std::string initialization_identity_;
  std::size_t model_width_;
  bool available_ = true;
  mutable std::size_t call_count_ = 0U;
  mutable bool bindings_match_ = false;
};

class RejectingQ8Replay final : public CompletedResetQ8Replay {
public:
  [[nodiscard]] std::optional<CompletedResetMomentSnapshot>
  replay(const CompletedResetQ8ReplayRequest &) const override {
    ++call_count_;
    return std::nullopt;
  }
  [[nodiscard]] std::size_t call_count() const noexcept { return call_count_; }

private:
  mutable std::size_t call_count_ = 0U;
};

class EchoQ8Replay final : public CompletedResetQ8Replay {
public:
  [[nodiscard]] std::optional<CompletedResetMomentSnapshot>
  replay(const CompletedResetQ8ReplayRequest &request) const override {
    ++call_count_;
    const bool expected_parameter =
        request.parameter().name().canonical_name() ==
            "input_projection.weight" &&
        request.parameter().shape().checked_element_count() == 4096U;
    const bool no_selected_elements =
        std::ranges::all_of(request.selected_elements(),
                            [](std::uint8_t value) { return value == 0U; });
    requests_match_ =
        requests_match_ && expected_parameter && no_selected_elements;
    return request.before();
  }
  [[nodiscard]] std::size_t call_count() const noexcept { return call_count_; }
  [[nodiscard]] bool requests_match() const noexcept { return requests_match_; }

private:
  mutable std::size_t call_count_ = 0U;
  mutable bool requests_match_ = true;
};

} // namespace kamerton::diagnostics::completed_reset_test_support
