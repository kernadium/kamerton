#include "completed_reset_internal.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::diagnostics::detail {
namespace {

[[nodiscard]] std::string hash_binary32(std::span<const std::uint32_t> bits) {
  cryptography::Sha256 digest;
  for (const std::uint32_t value : bits) {
    update_little_endian_word(digest, value);
  }
  return digest.finalize_hex();
}

void mark_row(const configuration::ParameterShapeDescriptor &descriptor,
              const CompletedResetEventSliceSnapshot &slice,
              std::span<std::uint8_t> selected) {
  const std::size_t width = dimension(descriptor, 1U);
  if (slice.intermediate_index() >
      std::numeric_limits<std::size_t>::max() / width) {
    fail(CompletedResetValidationRule::input_authentication);
  }
  const std::size_t start =
      static_cast<std::size_t>(slice.intermediate_index()) * width;
  if (start > selected.size() || width > selected.size() - start) {
    fail(CompletedResetValidationRule::event_slice_inventory);
  }
  std::ranges::fill(selected.subspan(start, width), std::uint8_t{1U});
}

void mark_column(const configuration::ParameterShapeDescriptor &descriptor,
                 const CompletedResetEventSliceSnapshot &slice,
                 std::span<std::uint8_t> selected) {
  const std::size_t rows = dimension(descriptor, 0U);
  const std::size_t columns = dimension(descriptor, 1U);
  if (slice.intermediate_index() >= columns) {
    fail(CompletedResetValidationRule::event_slice_inventory);
  }
  const std::size_t column =
      static_cast<std::size_t>(slice.intermediate_index());
  for (std::size_t row = 0U; row < rows; ++row) {
    selected[(row * columns) + column] = 1U;
  }
}

} // namespace

[[noreturn]] void fail(CompletedResetValidationRule rule) {
  throw DiagnosticError(rule);
}

void require_binary32_payload(const CompletedResetBinary32Payload &payload,
                              std::size_t expected_count,
                              CompletedResetValidationRule rule) {
  if (payload.bits().size() != expected_count ||
      hash_binary32(payload.bits()) != payload.sha256()) {
    fail(rule);
  }
}

void require_byte_payload(const CompletedResetBytePayload &payload,
                          std::size_t expected_count,
                          CompletedResetValidationRule rule) {
  if (payload.bytes().size() != expected_count ||
      cryptography::sha256_hex(payload.bytes()) != payload.sha256()) {
    fail(rule);
  }
}

void require_finite(std::span<const std::uint32_t> bits,
                    bool require_nonnegative) {
  for (const std::uint32_t word : bits) {
    const float value = std::bit_cast<float>(word);
    if (!std::isfinite(value) || (require_nonnegative && value < 0.0F)) {
      fail(CompletedResetValidationRule::snapshot_finite_domain);
    }
  }
}

std::string_view expected_representation(
    configuration::OptimizerVariant optimizer_variant,
    const configuration::ParameterShapeDescriptor &descriptor) {
  const bool uses_q8 =
      optimizer_variant ==
          configuration::OptimizerVariant::hybrid_blockwise_adamw8bit &&
      descriptor.kind() == configuration::ParameterKind::matrix_weight &&
      descriptor.shape().checked_element_count() >=
          blockwise_q8_element_threshold;
  return uses_q8 ? blockwise_q8_representation : binary32_representation;
}

std::uint64_t intermediate_cohort_ordinal(
    const configuration::ModelConfiguration &configuration,
    std::uint64_t block_number, std::uint64_t intermediate_index) {
  const auto model = static_cast<std::uint64_t>(configuration.model_width());
  const auto intermediate =
      static_cast<std::uint64_t>(configuration.intermediate_width());
  return model + (block_number * (model + intermediate)) + model +
         intermediate_index;
}

std::vector<std::uint8_t>
selected_elements(const configuration::ParameterShapeDescriptor &descriptor,
                  std::span<const CompletedResetEventSliceSnapshot> slices) {
  const std::uint64_t extent = descriptor.shape().checked_element_count();
  if (extent > std::numeric_limits<std::size_t>::max()) {
    fail(CompletedResetValidationRule::input_authentication);
  }
  std::vector<std::uint8_t> selected(static_cast<std::size_t>(extent), 0U);
  for (const auto &slice : slices) {
    const bool same_block =
        descriptor.block_ordinal().has_value() &&
        static_cast<std::uint64_t>(*descriptor.block_ordinal()) ==
            slice.block_number();
    if (!same_block) {
      continue;
    }
    const auto role = descriptor.graph_role();
    if (role == configuration::GraphParameterRole::block_up_projection_weight ||
        role ==
            configuration::GraphParameterRole::block_gate_projection_weight) {
      mark_row(descriptor, slice, selected);
    } else if (role == configuration::GraphParameterRole::
                           block_down_projection_weight) {
      mark_column(descriptor, slice, selected);
    }
  }
  return selected;
}

std::size_t dimension(const configuration::ParameterShapeDescriptor &descriptor,
                      std::size_t axis) {
  if (axis >= descriptor.shape().rank()) {
    fail(CompletedResetValidationRule::snapshot_inventory);
  }
  if (descriptor.shape().dimension(axis) >
      std::numeric_limits<std::size_t>::max()) {
    fail(CompletedResetValidationRule::input_authentication);
  }
  return static_cast<std::size_t>(descriptor.shape().dimension(axis));
}

} // namespace kamerton::diagnostics::detail
