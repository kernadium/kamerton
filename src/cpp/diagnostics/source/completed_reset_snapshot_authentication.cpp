#include "completed_reset_internal.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

namespace kamerton::diagnostics::detail {
namespace {

[[nodiscard]] configuration::OptimizerVariant
optimizer_variant(const configuration::AdmittedConfiguration &configuration) {
  if (!configuration.optimizer_configuration().has_value()) {
    fail(CompletedResetValidationRule::input_authentication);
  }
  return configuration.optimizer_configuration()->optimizer_variant();
}

void require_top_level(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::ParameterShapePlan &parameter_plan,
    const CompletedResetStateSnapshot &snapshot,
    configuration::OptimizerVariant variant) {
  const auto &fields = snapshot.fields();
  const bool valid =
      fields.schema_id == CompletedResetStateSnapshot::schema_id &&
      fields.configuration_sha256 == configuration.configuration_sha256() &&
      fields.optimizer_variant_id == configuration::identifier(variant) &&
      lowercase_sha256(fields.parameter_generation_id) &&
      snapshot.parameters().size() == parameter_plan.size();
  if (!valid) {
    fail(CompletedResetValidationRule::snapshot_authority);
  }
}

[[nodiscard]] const CompletedResetBinary32Payload &
required_binary32(const CompletedResetMomentSnapshot &moment) {
  if (!moment.binary32().has_value()) {
    fail(CompletedResetValidationRule::snapshot_representation);
  }
  return *moment.binary32();
}

void require_binary32_moment(const CompletedResetMomentSnapshot &moment,
                             std::size_t element_count) {
  if (moment.codes().has_value() || moment.scales().has_value()) {
    fail(CompletedResetValidationRule::snapshot_representation);
  }
  require_binary32_payload(required_binary32(moment), element_count,
                           CompletedResetValidationRule::snapshot_payload);
}

void require_q8_moment(
    const CompletedResetMomentSnapshot &moment, std::size_t element_count,
    const configuration::ParameterShapeDescriptor &descriptor) {
  if (moment.binary32().has_value() || !moment.codes().has_value() ||
      !moment.scales().has_value()) {
    fail(CompletedResetValidationRule::snapshot_representation);
  }
  require_byte_payload(*moment.codes(), element_count,
                       CompletedResetValidationRule::snapshot_payload);
  const std::uint64_t scale_count =
      (descriptor.shape().checked_element_count() + blockwise_q8_block_size -
       1U) /
      blockwise_q8_block_size;
  if (scale_count > std::numeric_limits<std::size_t>::max()) {
    fail(CompletedResetValidationRule::input_authentication);
  }
  require_binary32_payload(*moment.scales(),
                           static_cast<std::size_t>(scale_count),
                           CompletedResetValidationRule::snapshot_payload);
  require_finite(moment.scales()->bits(), true);
}

void require_moment(const CompletedResetMomentSnapshot &moment,
                    std::string_view expected_representation_id,
                    std::size_t element_count,
                    const configuration::ParameterShapeDescriptor &descriptor) {
  if (moment.representation_id() != expected_representation_id) {
    fail(CompletedResetValidationRule::snapshot_representation);
  }
  if (expected_representation_id == binary32_representation) {
    require_binary32_moment(moment, element_count);
  } else {
    require_q8_moment(moment, element_count, descriptor);
  }
}

void require_entry(const configuration::ParameterShapeDescriptor &expected,
                   const CompletedResetParameterSnapshot &actual,
                   configuration::OptimizerVariant variant) {
  if (actual.canonical_name() != expected.name().canonical_name() ||
      !std::ranges::equal(actual.dimensions(), expected.shape().dimensions())) {
    fail(CompletedResetValidationRule::snapshot_inventory);
  }
  const std::uint64_t extent = expected.shape().checked_element_count();
  if (extent > std::numeric_limits<std::size_t>::max()) {
    fail(CompletedResetValidationRule::input_authentication);
  }
  const auto count = static_cast<std::size_t>(extent);
  require_binary32_payload(actual.parameter(), count,
                           CompletedResetValidationRule::snapshot_payload);
  require_finite(actual.parameter().bits(), false);
  const std::string_view representation =
      expected_representation(variant, expected);
  require_moment(actual.first_moment(), representation, count, expected);
  require_moment(actual.second_moment(), representation, count, expected);
  if (representation == binary32_representation) {
    require_finite(required_binary32(actual.first_moment()).bits(), false);
    require_finite(required_binary32(actual.second_moment()).bits(), true);
  }
}

void require_product_domain(std::span<const std::uint32_t> bits) {
  for (const std::uint32_t word : bits) {
    const float value = std::bit_cast<float>(word);
    if (!std::isfinite(value) || word == 0x8000'0000U || value < 0.0F ||
        value > 1.0F) {
      fail(CompletedResetValidationRule::snapshot_finite_domain);
    }
  }
}

void require_cohorts(const configuration::ModelConfiguration &configuration,
                     const CompletedResetCohortSnapshot &cohorts) {
  const std::uint64_t count = configuration::update_cohort_count(configuration);
  if (count > std::numeric_limits<std::size_t>::max()) {
    fail(CompletedResetValidationRule::input_authentication);
  }
  const auto native_count = static_cast<std::size_t>(count);
  require_binary32_payload(cohorts.first_beta_product(), native_count,
                           CompletedResetValidationRule::snapshot_payload);
  require_binary32_payload(cohorts.second_beta_product(), native_count,
                           CompletedResetValidationRule::snapshot_payload);
  require_product_domain(cohorts.first_beta_product().bits());
  require_product_domain(cohorts.second_beta_product().bits());
}

void require_ledger(const configuration::ModelConfiguration &configuration,
                    const CompletedResetLedgerSnapshot &ledger) {
  require_byte_payload(ledger.canonical_payload(),
                       ledger.canonical_payload().bytes().size(),
                       CompletedResetValidationRule::snapshot_payload);
  if (!lowercase_sha256(ledger.initialization_identity_sha256())) {
    fail(CompletedResetValidationRule::ledger_domain);
  }
  std::optional<std::pair<std::uint64_t, std::uint64_t>> previous;
  for (const auto &entry : ledger.entries()) {
    const std::pair coordinate{entry.block_number(),
                               entry.intermediate_index()};
    const bool ordered = !previous.has_value() || coordinate > *previous;
    const bool in_domain =
        entry.block_number() <
            static_cast<std::uint64_t>(configuration.block_count()) &&
        entry.intermediate_index() <
            static_cast<std::uint64_t>(configuration.intermediate_width()) &&
        entry.reset_generation() != 0U &&
        entry.reset_generation() <= maximum_reset_generation;
    if (!ordered || !in_domain) {
      fail(CompletedResetValidationRule::ledger_domain);
    }
    previous = coordinate;
  }
}

} // namespace

void authenticate_snapshot(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::ParameterShapePlan &parameter_plan,
    const CompletedResetStateSnapshot &snapshot) {
  const auto variant = optimizer_variant(configuration);
  require_top_level(configuration, parameter_plan, snapshot, variant);
  for (std::uint64_t index = 0U; index < parameter_plan.size(); ++index) {
    require_entry(parameter_plan.at(index),
                  snapshot.parameters()[static_cast<std::size_t>(index)],
                  variant);
  }
  require_cohorts(configuration.model_configuration(), snapshot.cohorts());
  require_ledger(configuration.model_configuration(), snapshot.ledger());
  if (snapshot.last_reset_event().has_value()) {
    const auto &payload = snapshot.last_reset_event()->canonical_payload();
    require_byte_payload(payload, payload.bytes().size(),
                         CompletedResetValidationRule::snapshot_payload);
  }
}

} // namespace kamerton::diagnostics::detail
