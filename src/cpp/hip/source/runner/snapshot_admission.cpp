#include "training/training_internal.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <string_view>

#include "kamerton/contracts/protocol/consumed_versions.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::hip::runner::detail {
namespace {
namespace wire = ::kamerton::tensorpack::serialization;
using ::kamerton::contracts::protocol::detail::require_exact_object;

[[nodiscard]] const std::string &text(const JsonObject &object,
                                      std::string_view field) {
  return require_string(required(object, field, "snapshot authority"), field);
}

[[nodiscard]] std::uint64_t
validate_payload_extent(const JsonObject &record, std::uint64_t count,
                        dtypes::ElementDataType dtype,
                        std::uint64_t record_offset) {
  const auto &shape =
      require_array(required(record, "shape_dimensions", "record"), "shape");
  auto expected = wire::checked_add(record_offset, wire::record_header_size);
  expected = wire::checked_add(
      expected, wire::checked_add(text(record, "name").size(),
                                  wire::checked_multiply(shape.size(), 8U)));
  expected = wire::checked_add(expected, wire::padding_for(expected));
  const auto offset =
      report_update_count(required(record, "payload_offset_bytes", "record"));
  const auto bytes =
      report_update_count(required(record, "payload_byte_count", "record"));
  if (offset != expected ||
      bytes != wire::checked_multiply(count, dtypes::byte_count(dtype))) {
    throw TrainingStateArtifactError(
        "snapshot payload extent contradicts its record");
  }
  return wire::checked_add(offset, bytes);
}

[[nodiscard]] std::uint64_t
validate_payload_record(const JsonValue &value, std::uint64_t record_offset) {
  const auto &record = require_object(value, "snapshot payload record");
  constexpr std::array fields{
      std::string_view{"name"},
      std::string_view{"dtype_code"},
      std::string_view{"shape_dimensions"},
      std::string_view{"payload_offset_bytes"},
      std::string_view{"payload_byte_count"},
  };
  require_exact_fields(record, fields, "payload record");
  const auto *dtype = std::get_if<JsonNumber>(
      &required(record, "dtype_code", "record").storage);
  // TENSORPACK-001 v1 wire registry has exactly the contiguous codes 1..8.
  // This metadata membership check decodes no payload or numerical value.
  constexpr std::array types{
      dtypes::ElementDataType::binary32,   dtypes::ElementDataType::binary64,
      dtypes::ElementDataType::binary16,   dtypes::ElementDataType::bfloat16,
      dtypes::ElementDataType::unsigned8,  dtypes::ElementDataType::signed8,
      dtypes::ElementDataType::unsigned32, dtypes::ElementDataType::unsigned64,
  };
  if (text(record, "name").empty() || dtype == nullptr ||
      !std::isfinite(dtype->value) || dtype->value < 1.0 ||
      dtype->value > 8.0 ||
      dtype->value !=
          static_cast<double>(static_cast<std::uint8_t>(dtype->value))) {
    throw TrainingStateArtifactError(
        "snapshot payload name or dtype is malformed");
  }
  // The public record constructor owns the name grammar; use a bounded scalar
  // solely for that validation, never as an authenticated incoming tensor.
  static_cast<void>(tensorpack::TensorRecord(text(record, "name"),
                                             dtypes::ElementDataType::unsigned8,
                                             {}, {std::byte{0}}));
  const auto &shape =
      require_array(required(record, "shape_dimensions", "record"), "shape");
  if (shape.size() > 8U) { // TENSORPACK-001 v1 rank bound.
    throw TrainingStateArtifactError("snapshot tensor rank is unsupported");
  }
  std::uint64_t count = 1U;
  for (const auto &dimension : shape) {
    if (!is_canonical_positive_u64(require_string(dimension, "dimension"))) {
      throw TrainingStateArtifactError("snapshot dimension is malformed");
    }
    count = wire::checked_multiply(count, report_update_count(dimension));
  }
  return validate_payload_extent(
      record, count, types[static_cast<std::size_t>(dtype->value) - 1U],
      record_offset);
}

void validate_snapshot_identities(const JsonObject &snapshot,
                                  bool requires_target) {
  for (const auto *const field : {
           "configuration_sha256",
           "parameter_inventory_sha256",
           "parameter_generation_id",
           "parameter_fingerprint_sha256",
       }) {
    if (!is_lower_sha256(text(snapshot, field))) {
      throw TrainingStateArtifactError(
          "snapshot digest or generation is malformed");
    }
  }
  if (!::kamerton::contracts::protocol::detail::consumed_versions_match(
          snapshot)) {
    throw TrainingStateIdentityError(
        "snapshot consumed semantic versions differ");
  }
  if (!is_null(required(snapshot, "optimizer_state_identity", "snapshot")) ||
      !is_null(required(snapshot, "prng_identity", "snapshot"))) {
    throw TrainingStateArtifactError(
        "gradient snapshot has unsupported state identities");
  }
  for (const auto &input : require_array(
           required(snapshot, "input_artifact_identities", "snapshot"),
           "inputs")) {
    static_cast<void>(parse_content_identity(input));
  }
  const auto &target =
      required(snapshot, "target_artifact_identity", "snapshot");
  if (requires_target) {
    static_cast<void>(parse_content_identity(target));
  } else if (!is_null(target)) {
    throw TrainingStateArtifactError(
        "activation cache target identity must be null");
  }
}

void validate_snapshot_inventory(const JsonObject &snapshot) {
  const auto &inventory = require_object(
      required(snapshot, "payload_inventory_identity", "snapshot"),
      "inventory");
  constexpr std::array fields{
      std::string_view{"artifact"},
      std::string_view{"records"},
      std::string_view{"records_sha256"},
  };
  require_exact_fields(inventory, fields, "inventory");
  const auto artifact =
      parse_content_identity(required(inventory, "artifact", "inventory"));
  if (!is_lower_sha256(text(inventory, "records_sha256"))) {
    throw TrainingStateArtifactError("snapshot inventory digest is malformed");
  }
  std::uint64_t offset = wire::file_header_size;
  std::string previous;
  for (const auto &record :
       require_array(required(inventory, "records", "inventory"), "records")) {
    offset = validate_payload_record(record, offset);
    const auto &name = text(require_object(record, "record"), "name");
    if (!previous.empty() && !wire::unsigned_utf8_less(previous, name)) {
      throw TrainingStateArtifactError(
          "snapshot records are not in unique physical name order");
    }
    previous = name;
  }
  if (std::to_string(offset) != artifact.byte_count()) {
    throw TrainingStateArtifactError(
        "snapshot inventory extent differs from its file size");
  }
  if (text(inventory, "records_sha256") !=
      cryptography::sha256_hex(canonicalize_protocol_json(
          required(inventory, "records", "inventory")))) {
    throw TrainingStateArtifactError("snapshot records checksum differs");
  }
}

} // namespace

void validate_phase_snapshot(const JsonValue &value, const JsonObject &report) {
  constexpr auto fields = std::to_array<std::string_view>({
      "spec_versions",
      "file_format_versions",
      "protocol_versions",
      "configuration_sha256",
      "parameter_inventory_sha256",
      "parameter_generation_id",
      "parameter_fingerprint_sha256",
      "optimizer_state_identity",
      "prng_identity",
      "input_artifact_identities",
      "target_artifact_identity",
      "execution_identities",
      "producer_identity",
      "snapshot_identity",
      "payload_inventory_identity",
  });
  const auto &snapshot = require_exact_object(value, fields, "snapshot");
  const auto &phase = require_object(
      required(snapshot, "snapshot_identity", "snapshot"), "phase");
  constexpr auto phase_fields = std::to_array<std::string_view>(
      {"producer_verb", "phase", "type", "payload_artifact_name"});
  require_exact_fields(phase, phase_fields, "snapshot phase");
  const auto &type = text(phase, "type");
  const bool gradient = type == "gradient_snapshot_v1";
  const auto &phase_name = text(phase, "phase");
  if ((!gradient && type != "diagnostic_capture_v1" &&
       type != "activation_cache_v1") ||
      (phase_name != "forward" && phase_name != "backward") ||
      !is_protocol_verb(text(phase, "producer_verb")) ||
      !is_artifact_name(text(phase, "payload_artifact_name"))) {
    throw TrainingStateArtifactError(
        "producer snapshot tuple has an unknown format or malformed role");
  }
  validate_snapshot_identities(snapshot, type != "activation_cache_v1");
  validate_snapshot_inventory(snapshot);
  constexpr auto execution_fields = std::to_array<std::string_view>(
      {"requested_execution", "resolved_execution"});
  const auto &execution = require_exact_object(
      required(snapshot, "execution_identities", "snapshot"), execution_fields,
      "execution identities");
  for (const auto field : execution_fields) {
    static_cast<void>(
        parse_requested_execution(required(execution, field, "execution")));
  }
  validate_gradient_producer(
      required(snapshot, "producer_identity", "snapshot"));
  const bool cache = type == "activation_cache_v1";
  const auto *const backward_payload =
      gradient ? "gradient_snapshot" : "diagnostic_capture";
  if (phase_name != (cache ? "forward" : "backward") ||
      text(phase, "producer_verb") != text(report, "verb") ||
      text(phase, "payload_artifact_name") !=
          (cache ? "activation_cache" : backward_payload)) {
    throw TrainingStateIdentityError(
        "producer snapshot tuple is not an allowed graph phase");
  }
}

} // namespace kamerton::hip::runner::detail
