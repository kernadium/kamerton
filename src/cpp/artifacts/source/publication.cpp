#include "kamerton/artifacts/publication.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "kamerton/artifacts/error.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/parameter_shape_plan.hpp"
#include "kamerton/contracts/protocol/consumed_versions.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/tensorpack/record_inventory.hpp"

namespace kamerton::artifacts {
namespace {

namespace detail = contracts::protocol::detail;

[[nodiscard]] bool is_contained(const std::filesystem::path &base,
                                const std::filesystem::path &candidate) {
  const std::filesystem::path relative = candidate.lexically_relative(base);
  return !relative.empty() && relative != "." && !relative.is_absolute() &&
         *relative.begin() != "..";
}

[[nodiscard]] std::filesystem::path
resolve_declared(const std::filesystem::path &request_directory,
                 std::string_view declared) {
  if (!detail::is_declared_path(declared)) {
    throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                        "declared artifact path is not canonical");
  }
  return (request_directory / std::filesystem::path(declared))
      .lexically_normal();
}

void validate_output_identity(const OutputDeclaration &declaration) {
  if (!detail::is_artifact_name(declaration.name()) ||
      !detail::is_contract_id(declaration.contract_id()) ||
      !detail::is_media_type(declaration.media_type()) ||
      !detail::is_declared_path(declaration.path())) {
    throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                        "output declaration identity is not canonical");
  }
}

void validate_payload_identity(const ArtifactReference &reference,
                               std::span<const std::byte> bytes) {
  if (!detail::is_artifact_name(reference.name()) ||
      !detail::is_contract_id(reference.contract_id()) ||
      !detail::is_media_type(reference.media_type()) ||
      !detail::is_declared_path(reference.path()) ||
      !detail::is_canonical_positive_u64(reference.byte_count()) ||
      reference.byte_count() != std::to_string(bytes.size()) ||
      !detail::is_lower_sha256(reference.sha256()) ||
      reference.sha256() != cryptography::sha256_hex(bytes)) {
    throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                        "artifact reference does not authenticate its bytes");
  }
}

[[nodiscard]] std::vector<ArtifactWrite>
publication_writes(std::span<const ArtifactPayload> outputs,
                   std::span<const std::byte> report_bytes,
                   const PublicationPlan &plan) {
  std::vector<ArtifactWrite> writes;
  writes.reserve(outputs.size() + 1U);
  for (std::size_t index = 0U; index < outputs.size(); ++index) {
    writes.emplace_back(plan.output_destinations()[index],
                        std::vector<std::byte>(outputs[index].bytes().begin(),
                                               outputs[index].bytes().end()),
                        false);
  }
  writes.emplace_back(
      plan.report_destination(),
      std::vector<std::byte>(report_bytes.begin(), report_bytes.end()), true);
  return writes;
}

void preflight(std::span<const ArtifactWrite> writes,
               const ArtifactWriter &writer) {
  for (const ArtifactWrite &write : writes) {
    if (writer.exists(write.destination())) {
      throw ArtifactError(ArtifactErrorCode::output_commit_failed,
                          "a create-once destination already exists");
    }
  }
}

void validate_receipts(std::span<const ArtifactWrite> writes,
                       std::span<const ArtifactWriteReceipt> receipts) {
  if (writes.size() != receipts.size()) {
    throw ArtifactError(ArtifactErrorCode::output_commit_failed,
                        "writer returned an incomplete publication receipt");
  }
  for (std::size_t index = 0U; index < writes.size(); ++index) {
    const std::uint64_t byte_count =
        static_cast<std::uint64_t>(writes[index].bytes().size());
    if (receipts[index].destination() != writes[index].destination() ||
        receipts[index].byte_count() != byte_count ||
        receipts[index].sha256() !=
            cryptography::sha256_hex(writes[index].bytes())) {
      throw ArtifactError(
          ArtifactErrorCode::output_commit_failed,
          "writer receipt does not authenticate committed bytes");
    }
  }
}

} // namespace

ArtifactPayload::ArtifactPayload(ArtifactReference reference,
                                 std::vector<std::byte> bytes)
    : reference_(std::move(reference)), bytes_(std::move(bytes)) {
  validate_payload_identity(reference_, bytes_);
}

ArtifactPayload::ArtifactPayload(const OutputDeclaration &declaration,
                                 std::vector<std::byte> bytes)
    : reference_(declaration.name(), declaration.contract_id(),
                 declaration.media_type(), declaration.path(),
                 std::to_string(bytes.size()), cryptography::sha256_hex(bytes)),
      bytes_(std::move(bytes)) {
  validate_payload_identity(reference_, bytes_);
}

PublicationPlan::PublicationPlan(const RunnerRequest &request,
                                 const PublicationLocations &locations)
    : request_(request),
      output_directory_(resolve_declared(locations.request_directory,
                                         request.output_directory())),
      report_destination_(locations.report_destination.lexically_normal()) {
  const auto request_directory = locations.request_directory.lexically_normal();
  if (!request_directory.is_absolute() || !report_destination_.is_absolute() ||
      !is_contained(output_directory_, report_destination_)) {
    throw ArtifactError(ArtifactErrorCode::invalid_artifact,
                        "publication paths must be absolute and contained");
  }
  std::set<std::filesystem::path> paths{report_destination_};
  std::set<std::string, std::less<>> names;
  for (const OutputDeclaration &declaration : request_.expected_outputs()) {
    validate_output_identity(declaration);
    const std::filesystem::path destination =
        resolve_declared(request_directory, declaration.path());
    if (!is_contained(output_directory_, destination) ||
        !paths.insert(destination).second ||
        !names.insert(declaration.name()).second) {
      throw ArtifactError(
          ArtifactErrorCode::invalid_artifact,
          "publication destinations must be unique and contained");
    }
    output_destinations_.push_back(destination);
  }
}

ArtifactWrite::ArtifactWrite(std::filesystem::path destination,
                             std::vector<std::byte> bytes, bool report)
    : destination_(std::move(destination)), bytes_(std::move(bytes)),
      report_(report) {}

ArtifactWriteReceipt::ArtifactWriteReceipt(std::filesystem::path destination,
                                           std::uint64_t byte_count,
                                           std::string sha256)
    : destination_(std::move(destination)), byte_count_(byte_count),
      sha256_(std::move(sha256)) {}

PublicationReceipt::PublicationReceipt(
    std::vector<ArtifactWriteReceipt> artifacts)
    : artifacts_(std::move(artifacts)) {}

PublicationReceipt publish_artifacts(const PublicationPlan &plan,
                                     std::span<const ArtifactPayload> outputs,
                                     std::span<const std::byte> report_bytes,
                                     ArtifactWriter &writer) {
  if ((!outputs.empty() &&
       outputs.size() != plan.output_destinations().size()) ||
      report_bytes.empty()) {
    throw ArtifactError(ArtifactErrorCode::output_set_mismatch,
                        "successful output set is incomplete");
  }
  for (std::size_t index = 0U; index < outputs.size(); ++index) {
    const auto &reference = outputs[index].reference();
    const auto &declaration = plan.request().expected_outputs()[index];
    if (reference.name() != declaration.name() ||
        reference.contract_id() != declaration.contract_id() ||
        reference.media_type() != declaration.media_type() ||
        reference.path() != declaration.path()) {
      throw ArtifactError(
          ArtifactErrorCode::output_set_mismatch,
          "payload identity differs from its destination declaration");
    }
  }
  std::vector<ArtifactWrite> writes =
      publication_writes(outputs, report_bytes, plan);
  preflight(writes, writer);
  std::vector<ArtifactWriteReceipt> receipts =
      writer.publish_create_once(plan.output_directory(), writes);
  validate_receipts(writes, receipts);
  return PublicationReceipt(std::move(receipts));
}

namespace {

using configuration::json_fields::append;
using configuration::json_fields::text;

[[nodiscard]] detail::JsonValue
dimensions_json(std::span<const std::uint64_t> shape) {
  detail::JsonValue::Array result;
  for (const auto dimension : shape) {
    result.push_back(text(std::to_string(dimension)));
  }
  return {.storage = std::move(result)};
}

[[nodiscard]] std::string
parameter_inventory_sha256(const configuration::ModelConfiguration &model) {
  detail::JsonValue::Array inventory;
  for (const auto descriptor : configuration::plan_parameter_shapes(model)) {
    const auto block = descriptor.block_ordinal();
    detail::JsonObject row;
    append(row, "name", text(descriptor.name().canonical_name()));
    append(row, "shape", dimensions_json(descriptor.shape().dimensions()));
    append(row, "kind", text(configuration::identifier(descriptor.kind())));
    append(row, "graph_role",
           text(configuration::identifier(descriptor.graph_role())));
    detail::JsonValue block_json{.storage = nullptr};
    if (block.has_value()) {
      block_json = text(std::to_string(*block));
    }
    append(row, "block_ordinal", std::move(block_json));
    inventory.push_back({.storage = std::move(row)});
  }
  return cryptography::sha256_hex(
      detail::canonicalize_protocol_json({.storage = std::move(inventory)}));
}

[[nodiscard]] detail::JsonValue
payload_inventory_json(const ArtifactPayload &payload) {
  const auto bytes = payload.bytes();
  const auto inventory = tensorpack::authenticated_record_inventory(
      bytes, payload.reference().sha256(),
      {
          .maximum_file_bytes = bytes.size(),
          .maximum_tensor_count = std::numeric_limits<std::uint32_t>::max(),
          .maximum_total_payload_bytes = bytes.size(),
      });
  detail::JsonValue::Array records;
  for (const auto &record : inventory) {
    detail::JsonObject row;
    append(row, "name", text(record.name));
    append(row, "dtype_code",
           {
               .storage =
                   detail::JsonNumber{
                       .lexeme = std::to_string(record.dtype_code),
                       .value = static_cast<double>(record.dtype_code),
                   },
           });
    append(row, "shape_dimensions", dimensions_json(record.shape_dimensions));
    append(row, "payload_offset_bytes",
           text(std::to_string(record.payload_offset_bytes)));
    append(row, "payload_byte_count",
           text(std::to_string(record.payload_byte_count)));
    records.push_back({.storage = std::move(row)});
  }
  detail::JsonValue rows{.storage = std::move(records)};
  const auto digest =
      cryptography::sha256_hex(detail::canonicalize_protocol_json(rows));
  detail::JsonObject result;
  append(result, "artifact",
         contracts::protocol::content_identity_json(
             contracts::protocol::content_identity(payload.reference())));
  append(result, "records", std::move(rows));
  append(result, "records_sha256", text(digest));
  return {.storage = std::move(result)};
}

[[nodiscard]] detail::JsonValue
execution_identities_json(const contracts::protocol::RunnerRequest &request) {
  const auto document = detail::parse_protocol_json(request.canonical_json());
  const auto &object = detail::require_object(document, "request");
  const auto execution = detail::canonicalize_protocol_json(
      detail::required(object, "requested_execution", "request"));
  detail::JsonObject result;
  append(result, "requested_execution", detail::parse_protocol_json(execution));
  append(result, "resolved_execution", detail::parse_protocol_json(execution));
  return {.storage = std::move(result)};
}

[[nodiscard]] detail::JsonValue snapshot_identity_json(std::string_view verb,
                                                       bool cache) {
  detail::JsonObject result;
  append(result, "producer_verb", text(verb));
  append(result, "phase", text(cache ? "forward" : "backward"));
  append(result, "type",
         text(cache ? "activation_cache_v1" : "gradient_snapshot_v1"));
  append(result, "payload_artifact_name",
         text(cache ? "activation_cache" : "gradient_snapshot"));
  return {.storage = std::move(result)};
}

} // namespace

detail::JsonValue phase_snapshot_json(PhaseSnapshotSpec spec) {
  detail::JsonValue::Array inputs;
  inputs.push_back(contracts::protocol::content_identity_json(spec.input));
  detail::JsonObject snapshot = detail::consumed_versions();
  append(snapshot, "configuration_sha256",
         text(spec.configuration->configuration_sha256()));
  append(snapshot, "parameter_inventory_sha256",
         text(parameter_inventory_sha256(
             spec.configuration->model_configuration())));
  append(snapshot, "parameter_generation_id",
         text(spec.parameter_generation_id));
  append(snapshot, "parameter_fingerprint_sha256",
         text(spec.parameter_fingerprint_sha256));
  append(snapshot, "optimizer_state_identity", {.storage = nullptr});
  append(snapshot, "prng_identity", {.storage = nullptr});
  append(snapshot, "input_artifact_identities", {.storage = std::move(inputs)});
  detail::JsonValue target_json{.storage = nullptr};
  if (spec.target.has_value()) {
    target_json = contracts::protocol::content_identity_json(*spec.target);
  }
  append(snapshot, "target_artifact_identity", std::move(target_json));
  append(snapshot, "execution_identities",
         execution_identities_json(*spec.request));
  append(snapshot, "producer_identity", std::move(spec.producer));
  append(snapshot, "snapshot_identity",
         snapshot_identity_json(spec.producer_verb, spec.forward_cache));
  append(snapshot, "payload_inventory_identity",
         payload_inventory_json(*spec.payload));
  return {.storage = std::move(snapshot)};
}

configuration::TensorShape
graph_source_tensor_shape(const configuration::WorkloadConfiguration &workload,
                          const configuration::ModelConfiguration &model,
                          std::string_view name) {
  const auto batch = static_cast<std::uint64_t>(workload.batch_size());
  if (name == "target" &&
      workload.loss_identity() ==
          configuration::LossIdentity::softmax_cross_entropy) {
    return configuration::TensorShape(std::array{batch});
  }
  const auto width =
      name == "input" ? model.input_width() : model.output_width();
  return configuration::TensorShape(
      std::array{batch, static_cast<std::uint64_t>(width)});
}

} // namespace kamerton::artifacts
