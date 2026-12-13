#include "kamerton/configuration/optimizer_state_descriptor.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/configuration/checked_arithmetic.hpp"
#include "kamerton/configuration/initialization.hpp"
#include "kamerton/configuration/parameter_shape_plan.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "optimizer_descriptor_cursor.hpp"
#include "optimizer_descriptor_internal.hpp"

namespace kamerton::configuration {
namespace {

constexpr std::string_view contract_id = "kamerton:optimizer_state:1.0";

[[nodiscard]] std::vector<std::byte> bytes_from_ascii(std::string_view text) {
  return ascii_bytes(text);
}

[[nodiscard]] OptimizerVariant parse_variant(std::string_view value) {
  if (value == "adamw32") {
    return OptimizerVariant::adamw32;
  }
  if (value == "hybrid_blockwise_adamw8bit") {
    return OptimizerVariant::hybrid_blockwise_adamw8bit;
  }
  throw ConfigurationError("optimizer-state descriptor variant is closed");
}

[[nodiscard]] PayloadIdentity
parse_payload_identity(detail::OptimizerDescriptorCursor &cursor) {
  cursor.expect("{\"byte_count\":");
  const std::uint64_t byte_count =
      cursor.read_quoted_u64(std::numeric_limits<std::uint64_t>::max(), true);
  cursor.expect(",\"sha256\":");
  std::string sha256 = cursor.read_sha256();
  cursor.expect("}");
  return PayloadIdentity(byte_count, std::move(sha256));
}

void append_payload_identity(std::string &target,
                             const PayloadIdentity &identity) {
  target += "{\"byte_count\":\"";
  target += std::to_string(identity.byte_count());
  target += "\",\"sha256\":\"";
  target += identity.sha256();
  target += "\"}";
}

} // namespace

PayloadIdentity::PayloadIdentity(std::uint64_t byte_count, std::string sha256)
    : byte_count_(byte_count), sha256_(std::move(sha256)) {
  if (byte_count_ == 0U || !detail::descriptor_digest_is_valid(sha256_)) {
    throw ConfigurationError("payload identity is invalid");
  }
}

PayloadIdentity payload_identity(std::span<const std::byte> bytes) {
  if (bytes.empty()) {
    throw ConfigurationError("optimizer-state member is empty");
  }
  return PayloadIdentity(static_cast<std::uint64_t>(bytes.size()),
                         cryptography::sha256_hex(bytes));
}

std::vector<std::byte>
encode_optimizer_state_descriptor(const OptimizerStateDescriptor &descriptor) {
  if (!detail::descriptor_digest_is_valid(descriptor.configuration_sha256) ||
      !detail::descriptor_digest_is_valid(descriptor.parameter_generation_id)) {
    throw ConfigurationError("optimizer-state descriptor authority is invalid");
  }
  std::string text;
  text.reserve(maximum_optimizer_descriptor_byte_count);
  text += "{\"configuration_sha256\":\"";
  text += descriptor.configuration_sha256;
  text += "\",\"contract_id\":\"";
  text += contract_id;
  text += "\",\"neuron_reset_generation_ledger\":";
  append_payload_identity(text, descriptor.neuron_reset_generation_ledger);
  text += ",\"optimizer_state_compatibility\":";
  for (const auto byte : descriptor.compatibility.canonical_bytes()) {
    text.push_back(static_cast<char>(std::to_integer<unsigned char>(byte)));
  }
  text += ",\"optimizer_state_compatibility_sha256\":\"";
  text += descriptor.compatibility.sha256();
  text += "\",\"optimizer_variant\":\"";
  text += identifier(descriptor.optimizer_variant);
  text += "\",\"parameter_generation_id\":\"";
  text += descriptor.parameter_generation_id;
  text += "\",\"state_tensorpack\":";
  append_payload_identity(text, descriptor.state_tensorpack);
  text += '}';
  if (text.size() > maximum_optimizer_descriptor_byte_count) {
    throw ConfigurationError("optimizer-state descriptor exceeds its bound");
  }
  return bytes_from_ascii(text);
}

OptimizerStateDescriptor
decode_optimizer_state_descriptor(std::span<const std::byte> bytes,
                                  const PayloadIdentity &identity) {
  if (identity.byte_count() > maximum_optimizer_descriptor_byte_count ||
      identity.byte_count() != bytes.size() ||
      cryptography::sha256_hex(bytes) != identity.sha256()) {
    throw ConfigurationError("optimizer-state descriptor did not authenticate");
  }
  detail::OptimizerDescriptorCursor cursor(bytes);
  cursor.expect("{\"configuration_sha256\":");
  std::string configuration_sha256 = cursor.read_sha256();
  cursor.expect(",\"contract_id\":");
  if (cursor.read_ascii_string() != contract_id) {
    throw ConfigurationError("optimizer-state descriptor contract changed");
  }
  cursor.expect(",\"neuron_reset_generation_ledger\":");
  PayloadIdentity ledger = parse_payload_identity(cursor);
  cursor.expect(",\"optimizer_state_compatibility\":");
  const auto compatibility_bytes =
      cursor.read_flat_object(OptimizerStateCompatibility::maximum_byte_count);
  cursor.expect(",\"optimizer_state_compatibility_sha256\":");
  const auto compatibility_sha256 = cursor.read_sha256();
  const auto compatibility = parse_optimizer_state_compatibility(
      compatibility_bytes, compatibility_sha256);
  cursor.expect(",\"optimizer_variant\":");
  const auto variant = parse_variant(cursor.read_ascii_string());
  if (compatibility.optimizer_variant() != variant) {
    throw ConfigurationError(
        "optimizer descriptor variant disagrees with compatibility record");
  }
  cursor.expect(",\"parameter_generation_id\":");
  std::string parameter_generation = cursor.read_sha256();
  cursor.expect(",\"state_tensorpack\":");
  PayloadIdentity state = parse_payload_identity(cursor);
  cursor.expect("}");
  cursor.finish();
  OptimizerStateDescriptor descriptor{
      .configuration_sha256 = std::move(configuration_sha256),
      .compatibility = compatibility,
      .optimizer_variant = variant,
      .parameter_generation_id = std::move(parameter_generation),
      .neuron_reset_generation_ledger = std::move(ledger),
      .state_tensorpack = std::move(state),
  };
  if (encode_optimizer_state_descriptor(descriptor) !=
      std::vector<std::byte>(bytes.begin(), bytes.end())) {
    throw ConfigurationError("optimizer-state descriptor is not canonical");
  }
  return descriptor;
}

std::optional<std::string>
try_format_graph_block_prefix(std::uint64_t block_ordinal) {
  constexpr std::uint64_t maximum_block_ordinal = 99'999'999U;
  if (block_ordinal > maximum_block_ordinal) {
    return std::nullopt;
  }
  std::array<char, 8U> digits{};
  std::uint64_t remaining = block_ordinal;
  for (std::size_t reverse_index = digits.size(); reverse_index > 0U;
       --reverse_index) {
    digits[reverse_index - 1U] =
        static_cast<char>('0' + static_cast<char>(remaining % 10U));
    remaining /= 10U;
  }
  return "blocks." + std::string(digits.data(), digits.size()) + ".";
}

std::uint64_t
update_cohort_count(const ModelConfiguration &model_configuration) noexcept {
  const auto model_width =
      static_cast<std::uint64_t>(model_configuration.model_width());
  const auto intermediate_width =
      static_cast<std::uint64_t>(model_configuration.intermediate_width());
  const auto block_count =
      static_cast<std::uint64_t>(model_configuration.block_count());
  const auto output_width =
      static_cast<std::uint64_t>(model_configuration.output_width());
  return (2U * model_width) +
         (block_count * (model_width + intermediate_width)) + output_width;
}

ActivationCachePlanBounds
activation_cache_plan_bounds(const ModelConfiguration &model,
                             const WorkloadConfiguration &workload,
                             std::uint64_t records_per_block) {
  const auto parameters = plan_parameter_shapes(model);
  const auto block_count = static_cast<std::uint64_t>(model.block_count());
  const std::uint64_t record_count = checked_add_u64(
      parameters.size(),
      checked_add_u64(
          6U,
          checked_multiply_u64(records_per_block, block_count,
                               "activation cache record count overflow"),
          "activation cache record count overflow"),
      "activation cache record count overflow");
  const std::uint64_t initial_elements =
      checked_multiply_u64(static_cast<std::uint64_t>(workload.batch_size()),
                           static_cast<std::uint64_t>(std::max({
                               model.input_width(),
                               model.model_width(),
                               model.intermediate_width(),
                               model.output_width(),
                           })),
                           "activation cache element count overflow");
  const std::string last_prefix =
      format_graph_block_prefix(block_count - 1U, [] {
        return ConfigurationError(
            "block number is outside the GRAPH-001 name grammar");
      });
  const std::size_t initial_name_bytes =
      last_prefix.size() +
      std::string_view("normalization.inverse_root_mean_square").size();
  ActivationCachePlanBounds bounds{
      .record_count = record_count,
      .maximum_elements = initial_elements,
      .maximum_name_bytes = initial_name_bytes,
  };
  for (const ParameterShapeDescriptor descriptor : parameters) {
    bounds.maximum_elements = std::max(
        bounds.maximum_elements, descriptor.shape().checked_element_count());
    bounds.maximum_name_bytes =
        std::max(bounds.maximum_name_bytes,
                 std::string_view("parameters.").size() +
                     descriptor.name().canonical_name().size());
  }
  return bounds;
}

} // namespace kamerton::configuration

namespace kamerton::configuration::detail {
bool descriptor_digest_is_valid(std::string_view value) noexcept {
  return cryptography::is_lowercase_sha256(value);
}
} // namespace kamerton::configuration::detail
