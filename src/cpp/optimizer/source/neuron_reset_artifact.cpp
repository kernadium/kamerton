#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"

#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "kamerton/configuration/initialization.hpp"
#include "kamerton/configuration/semantic_versions.hpp"
#include "kamerton/optimizer/representation/artifact_cursor.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::optimizer::representation {
namespace {

namespace representation = ::kamerton::contracts::optimizer_reset;
namespace tensorpack_wire = ::kamerton::tensorpack::serialization;

constexpr std::string_view ledger_prefix =
    "{\"initialization_event_identity_sha256\":";
constexpr std::string_view entries_prefix =
    ",\"neuron_reset_generation_entries\":[";
constexpr std::string_view entry_prefix = "{\"block_number\":";
constexpr std::string_view entry_middle = ",\"intermediate_index\":";
constexpr std::string_view generation_prefix = ",\"neuron_reset_generation\":";
constexpr std::string_view ledger_suffix =
    "],\"schema\":\"kamerton.neuron-reset-generation-ledger/v1\"}";
constexpr std::string_view event_schema = "kamerton.neuron-reset-event/v1";

[[noreturn]] void invalid(std::string_view message) {
  throw ArtifactError(ArtifactErrorCode::invalid_artifact, message);
}

[[nodiscard]] std::vector<std::byte> bytes_from_ascii(std::string_view text) {
  return ::kamerton::configuration::ascii_bytes(text);
}

void append_event_slice(std::string &output,
                        const representation::EventSlice &slice) {
  output += "{\"block_number\":\"";
  output += std::to_string(slice.selection.coordinate.block_number);
  output += "\",\"intermediate_index\":\"";
  output += std::to_string(slice.selection.coordinate.intermediate_index);
  output += "\",\"neuron_reset_generation\":";
  output += std::to_string(slice.selection.neuron_reset_generation);
  output += ",\"reset_slice_sha256\":{\"down_projection_column\":\"";
  output += slice.down_projection_column_sha256;
  output += "\",\"gate_projection_row\":\"";
  output += slice.gate_projection_row_sha256;
  output += "\",\"up_projection_row\":\"";
  output += slice.up_projection_row_sha256;
  output += "\"},\"update_cohort_ordinal\":\"";
  output += std::to_string(slice.selection.update_cohort_ordinal);
  output += "\"}";
}

void append_float_values(std::vector<std::byte> &preimage,
                         std::span<const float> values) {
  for (const float value : values) {
    std::array<std::byte, sizeof(std::uint32_t)> bytes{};
    std::size_t offset = 0U;
    tensorpack_wire::write_unsigned(
        bytes, offset, std::bit_cast<std::uint32_t>(value), bytes.size());
    preimage.insert(preimage.end(), bytes.begin(), bytes.end());
  }
}

} // namespace

ArtifactError::ArtifactError(ArtifactErrorCode code, std::string_view message)
    : std::runtime_error(std::string(message)), code_(code) {}

std::string parameter_seed_identity(std::uint64_t seed) {
  return ::kamerton::configuration::format_parameter_seed(seed);
}

std::vector<std::byte>
encode_ledger(const contracts::optimizer_reset::Ledger &ledger) {
  std::string text;
  text += ledger_prefix;
  text.push_back('"');
  text += ledger.initialization_event_identity_sha256;
  text.push_back('"');
  text += entries_prefix;
  for (std::size_t index = 0U; index < ledger.entries.size(); ++index) {
    if (index != 0U) {
      text.push_back(',');
    }
    const auto &entry = ledger.entries[index];
    text += entry_prefix;
    text.push_back('"');
    text += std::to_string(entry.coordinate.block_number);
    text += '\"';
    text += entry_middle;
    text.push_back('"');
    text += std::to_string(entry.coordinate.intermediate_index);
    text += '\"';
    text += generation_prefix;
    text += std::to_string(entry.neuron_reset_generation);
    text.push_back('}');
  }
  text += ledger_suffix;
  return bytes_from_ascii(text);
}

contracts::optimizer_reset::Ledger
decode_ledger(std::span<const std::byte> bytes,
              std::uint64_t expected_byte_count,
              std::string_view expected_sha256) {
  if (expected_byte_count != bytes.size() ||
      !tensorpack_wire::is_lowercase_sha256(expected_sha256) ||
      !tensorpack_wire::sha256_equal(tensorpack_wire::sha256_hex(bytes),
                                     expected_sha256)) {
    invalid("neuron reset ledger did not authenticate");
  }
  try {
    ArtifactCursor cursor(bytes);
    cursor.expect(ledger_prefix);
    std::string initialization_identity = cursor.read_sha256();
    cursor.expect(entries_prefix);
    std::vector<representation::LedgerEntry> entries;
    entries.reserve(bytes.size() / 80U);
    while (!cursor.next_is(']')) {
      if (!entries.empty()) {
        cursor.expect(",");
      }
      cursor.expect(entry_prefix);
      const std::uint64_t block = cursor.read_quoted_u64(
          std::numeric_limits<std::uint64_t>::max(), false);
      cursor.expect(entry_middle);
      const std::uint64_t intermediate = cursor.read_quoted_u64(
          std::numeric_limits<std::uint64_t>::max(), false);
      cursor.expect(generation_prefix);
      const std::uint32_t generation =
          cursor.read_u32(std::numeric_limits<std::uint32_t>::max());
      cursor.expect("}");
      entries.push_back({
          .coordinate =
              {
                  .block_number = block,
                  .intermediate_index = intermediate,
              },
          .neuron_reset_generation = generation,
      });
    }
    cursor.expect(ledger_suffix);
    cursor.finish();
    representation::Ledger ledger{
        .initialization_event_identity_sha256 =
            std::move(initialization_identity),
        .entries = std::move(entries),
    };
    if (encode_ledger(ledger) !=
        std::vector<std::byte>(bytes.begin(), bytes.end())) {
      invalid("neuron reset ledger is not canonical");
    }
    return ledger;
  } catch (const ArtifactCursorError &error) {
    invalid(error.what());
  }
}

std::vector<float> authenticate_tensor_material(
    const contracts::optimizer_reset::TensorMaterialView &material,
    const contracts::optimizer_reset::TensorMaterialExpectation &expected) {
  if (expected.extent > std::numeric_limits<std::uint64_t>::max() / 4U) {
    throw ArtifactError(ArtifactErrorCode::extent_unrepresentable,
                        "reset material extent overflowed");
  }
  const std::uint64_t expected_bytes = expected.extent * 4U;
  if (material.parameter_name != expected.parameter_name ||
      material.axis != expected.axis ||
      material.fixed_index != expected.fixed_index ||
      material.extent != expected.extent ||
      material.payload.size() != expected_bytes ||
      !tensorpack_wire::is_lowercase_sha256(material.payload_sha256) ||
      !tensorpack_wire::sha256_equal(
          tensorpack_wire::sha256_hex(material.payload),
          material.payload_sha256)) {
    invalid("reset tensor material binding changed");
  }
  if (expected.extent > std::numeric_limits<std::size_t>::max()) {
    throw ArtifactError(ArtifactErrorCode::extent_unrepresentable,
                        "reset material extent exceeds native size");
  }
  std::vector<float> values;
  values.reserve(static_cast<std::size_t>(expected.extent));
  for (std::size_t offset = 0U; offset < material.payload.size();
       offset += 4U) {
    const std::uint32_t bits =
        std::to_integer<std::uint32_t>(material.payload[offset]) |
        (std::to_integer<std::uint32_t>(material.payload[offset + 1U]) << 8U) |
        (std::to_integer<std::uint32_t>(material.payload[offset + 2U]) << 16U) |
        (std::to_integer<std::uint32_t>(material.payload[offset + 3U]) << 24U);
    const float value = std::bit_cast<float>(bits);
    if (!std::isfinite(value)) {
      invalid("reset tensor material is nonfinite");
    }
    values.push_back(value);
  }
  return values;
}

std::string slice_sha256(std::string_view parameter_name,
                         std::span<const float> values) {
  std::vector<std::byte> preimage;
  constexpr char domain[] = "kamerton.neuron-reset-slice/v1\0";
  const auto domain_bytes =
      std::as_bytes(std::span{domain}.first(sizeof(domain) - 1U));
  preimage.insert(preimage.end(), domain_bytes.begin(), domain_bytes.end());
  const auto parameter_name_bytes =
      std::as_bytes(std::span(parameter_name.data(), parameter_name.size()));
  preimage.insert(preimage.end(), parameter_name_bytes.begin(),
                  parameter_name_bytes.end());
  constexpr char dtype_separator[] = "\0fp32\0";
  const auto dtype_bytes = std::as_bytes(
      std::span{dtype_separator}.first(sizeof(dtype_separator) - 1U));
  preimage.insert(preimage.end(), dtype_bytes.begin(), dtype_bytes.end());
  std::array<char, 32U> element_count{};
  const auto [count_end, count_error] =
      std::to_chars(element_count.begin(), element_count.end(), values.size());
  if (count_error != std::errc{}) {
    throw ArtifactError(ArtifactErrorCode::extent_unrepresentable,
                        "reset slice element count cannot be rendered");
  }
  const auto element_count_bytes = std::as_bytes(std::span{element_count}.first(
      static_cast<std::size_t>(count_end - element_count.data())));
  preimage.insert(preimage.end(), element_count_bytes.begin(),
                  element_count_bytes.end());
  constexpr std::array<std::byte, 1U> terminator{std::byte{0}};
  preimage.insert(preimage.end(), terminator.begin(), terminator.end());
  append_float_values(preimage, values);
  return tensorpack_wire::sha256_hex(preimage);
}

std::vector<std::byte>
encode_event(const contracts::optimizer_reset::Event &event,
             bool include_post_generation) {
  std::string output;
  output.reserve(1024U + (event.selected_slices.size() * 384U));
  output += "{\"action_identity_sha256\":\"";
  output += event.action_identity_sha256;
  output += "\",\"file_format_versions\":";
  output += configuration::record_version_map_json(
      configuration::SemanticRecord::neuron_reset_event,
      configuration::VersionCategory::file_format);
  output += ",\"initialization_event_identity_sha256\":\"";
  output += event.initialization_event_identity_sha256;
  output += "\",\"optimizer_variant\":\"";
  output += event.optimizer_variant;
  output += "\",\"parameter_seed\":\"";
  output += event.parameter_seed;
  output += "\",\"policy_identity_sha256\":";
  if (event.policy_identity_sha256.has_value()) {
    output.push_back('"');
    output += *event.policy_identity_sha256;
    output.push_back('"');
  } else {
    output += "null";
  }
  output += ",\"post_neuron_reset_generation_ledger_sha256\":\"";
  output += event.post_generation_ledger_sha256;
  if (include_post_generation) {
    output += "\",\"post_parameter_generation_id\":\"";
    output += event.post_parameter_generation_id;
  }
  output += "\",\"pre_neuron_reset_generation_ledger_sha256\":\"";
  output += event.pre_generation_ledger_sha256;
  output += "\",\"pre_parameter_generation_id\":\"";
  output += event.pre_parameter_generation_id;
  output += "\",\"protocol_versions\":";
  output += configuration::record_version_map_json(
      configuration::SemanticRecord::neuron_reset_event,
      configuration::VersionCategory::protocol);
  output += ",\"schema\":\"";
  output += event_schema;
  output += "\",\"selected_slices\":[";
  for (std::size_t index = 0U; index < event.selected_slices.size(); ++index) {
    if (index != 0U) {
      output.push_back(',');
    }
    append_event_slice(output, event.selected_slices[index]);
  }
  output += "],\"spec_versions\":";
  output += configuration::record_version_map_json(
      configuration::SemanticRecord::neuron_reset_event,
      configuration::VersionCategory::spec);
  output += '}';
  return bytes_from_ascii(output);
}

} // namespace kamerton::optimizer::representation
