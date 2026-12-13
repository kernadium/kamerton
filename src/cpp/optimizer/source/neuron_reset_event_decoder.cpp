#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"

#include <algorithm>
#include <limits>

#include "kamerton/configuration/semantic_versions.hpp"
#include "kamerton/optimizer/representation/artifact_cursor.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::optimizer::representation {
namespace reset = contracts::optimizer_reset;
namespace wire = tensorpack::serialization;
namespace {

reset::Event read_authorities(ArtifactCursor &cursor) {
  reset::Event event;
  cursor.expect("{\"action_identity_sha256\":");
  event.action_identity_sha256 = cursor.read_sha256();
  cursor.expect(",\"file_format_versions\":" +
                configuration::record_version_map_json(
                    configuration::SemanticRecord::neuron_reset_event,
                    configuration::VersionCategory::file_format));
  cursor.expect(",\"initialization_event_identity_sha256\":");
  event.initialization_event_identity_sha256 = cursor.read_sha256();
  cursor.expect(",\"optimizer_variant\":");
  event.optimizer_variant = cursor.read_ascii_string();
  cursor.expect(",\"parameter_seed\":");
  event.parameter_seed = cursor.read_ascii_string();
  cursor.expect(",\"policy_identity_sha256\":");
  if (cursor.next_is('n')) {
    cursor.expect("null");
  } else {
    event.policy_identity_sha256 = cursor.read_sha256();
  }
  cursor.expect(",\"post_neuron_reset_generation_ledger_sha256\":");
  event.post_generation_ledger_sha256 = cursor.read_sha256();
  cursor.expect(",\"post_parameter_generation_id\":");
  event.post_parameter_generation_id = cursor.read_sha256();
  cursor.expect(",\"pre_neuron_reset_generation_ledger_sha256\":");
  event.pre_generation_ledger_sha256 = cursor.read_sha256();
  cursor.expect(",\"pre_parameter_generation_id\":");
  event.pre_parameter_generation_id = cursor.read_sha256();
  return event;
}

reset::EventSlice read_slice(ArtifactCursor &cursor) {
  constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
  reset::EventSlice slice;
  cursor.expect("{\"block_number\":");
  slice.selection.coordinate.block_number =
      cursor.read_quoted_u64(maximum, false);
  cursor.expect(",\"intermediate_index\":");
  slice.selection.coordinate.intermediate_index =
      cursor.read_quoted_u64(maximum, false);
  cursor.expect(",\"neuron_reset_generation\":");
  slice.selection.neuron_reset_generation =
      cursor.read_u32(reset::maximum_neuron_reset_generation);
  cursor.expect(",\"reset_slice_sha256\":{\"down_projection_column\":");
  slice.down_projection_column_sha256 = cursor.read_sha256();
  cursor.expect(",\"gate_projection_row\":");
  slice.gate_projection_row_sha256 = cursor.read_sha256();
  cursor.expect(",\"up_projection_row\":");
  slice.up_projection_row_sha256 = cursor.read_sha256();
  cursor.expect("},\"update_cohort_ordinal\":");
  slice.selection.update_cohort_ordinal =
      cursor.read_quoted_u64(maximum, false);
  cursor.expect("}");
  return slice;
}

reset::Event parse_event(std::span<const std::byte> bytes) {
  ArtifactCursor cursor(bytes);
  auto event = read_authorities(cursor);
  cursor.expect(",\"protocol_versions\":" +
                configuration::record_version_map_json(
                    configuration::SemanticRecord::neuron_reset_event,
                    configuration::VersionCategory::protocol));
  cursor.expect(",\"schema\":\"kamerton.neuron-reset-event/"
                "v1\",\"selected_slices\":[");
  while (!cursor.next_is(']')) {
    if (!event.selected_slices.empty()) {
      cursor.expect(",");
    }
    auto slice = read_slice(cursor);
    if (!event.selected_slices.empty() &&
        !(event.selected_slices.back().selection.coordinate <
          slice.selection.coordinate)) {
      throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                          "reset event coordinates must be sorted and unique");
    }
    event.selected_slices.push_back(std::move(slice));
  }
  cursor.expect("],\"spec_versions\":" +
                configuration::record_version_map_json(
                    configuration::SemanticRecord::neuron_reset_event,
                    configuration::VersionCategory::spec));
  cursor.expect("}");
  cursor.finish();
  if (event.selected_slices.empty() ||
      !std::ranges::equal(encode_event(event), bytes)) {
    throw ArtifactError(
        ArtifactErrorCode::invalid_artifact,
        "reset event must contain exact nonempty canonical records");
  }
  return event;
}

} // namespace

reset::Event decode_event(std::span<const std::byte> bytes,
                          std::uint64_t expected_byte_count,
                          std::string_view expected_sha256) {
  constexpr std::uint64_t maximum_member_bytes = 16ULL * 1024ULL * 1024ULL;
  if (bytes.empty() || bytes.size() > maximum_member_bytes ||
      bytes.size() != expected_byte_count ||
      !wire::is_lowercase_sha256(expected_sha256) ||
      !wire::sha256_equal(wire::sha256_hex(bytes), expected_sha256)) {
    throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                        "reset event exact content did not authenticate");
  }
  try {
    return parse_event(bytes);
  } catch (const ArtifactCursorError &error) {
    throw ArtifactError(ArtifactErrorCode::invalid_artifact, error.what());
  }
}

} // namespace kamerton::optimizer::representation
