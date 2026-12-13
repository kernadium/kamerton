#include "kamerton/contracts/protocol/selftest_inventory.hpp"

#include <algorithm>
#include <array>
#include <set>
#include <string>
#include <string_view>
#include <utility>

#include "kamerton/contracts/protocol/consumed_versions.hpp"
#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::contracts::protocol::detail {
namespace {

constexpr std::string_view role = "shared common selftest inventory";

[[noreturn]] void invalid_inventory() {
  throw SelftestInventoryError("shared common selftest inventory is invalid");
}

[[nodiscard]] const std::string &field(const JsonObject &object,
                                       std::string_view name) {
  return require_string(required(object, name, role), role);
}

struct CommonIdentity final {
  std::string_view fixture;
  std::string_view contract;
  std::string_view encoding;
};

constexpr std::array<CommonIdentity, 4> common_identities{
    {
        {
            .fixture = "dtype_scalar_conversion_kat",
            .contract = "kamerton:scalar_conversion_kat:1.0",
            .encoding =
                "little_endian_words_utf8_route_order_retained_vector_order",
        },
        {
            .fixture = "initialization_kat",
            .contract = "kamerton:initialization:1.0",
            .encoding = "retained_parameter_tensorpack",
        },
        {
            .fixture = "normal_random_numbers_kat",
            .contract = "kamerton:engine_protocol:1.0",
            .encoding = "binary32_little_endian_vector_order",
        },
        {
            .fixture = "random_permutation_kat",
            .contract = "kamerton:engine_protocol:1.0",
            .encoding = "uint32_little_endian_vector_order",
        },
    },
};

[[nodiscard]] std::set<std::string>
artifact_digests(const JsonObject &inventory) {
  std::set<std::string> digests;
  std::string previous_path;
  for (const auto &value :
       require_array(required(inventory, "artifacts", role), role)) {
    const auto &artifact = require_object(value, role);
    const auto &digest = field(artifact, "sha256");
    const auto &path = field(artifact, "path");
    if (!is_lower_sha256(digest) ||
        !is_canonical_positive_u64(field(artifact, "byte_count")) ||
        path != "objects/sha256/" + digest.substr(0U, 2U) + "/" + digest ||
        path <= previous_path || !digests.insert(digest).second) {
      invalid_inventory();
    }
    previous_path = path;
  }
  return digests;
}

void validate_row(const JsonValue &value, const CommonIdentity &identity,
                  const std::set<std::string> &digests) {
  constexpr auto fields = std::to_array<std::string_view>({
      "fixture_id",
      "purpose",
      "contract_id",
      "input_sha256",
      "comparison",
  });
  const auto &row = require_object(value, role);
  require_exact_fields(row, fields, role);
  if (field(row, "fixture_id") != identity.fixture ||
      field(row, "purpose") != identity.fixture ||
      field(row, "contract_id") != identity.contract ||
      !digests.contains(field(row, "input_sha256"))) {
    invalid_inventory();
  }
  const auto &comparison =
      require_object(required(row, "comparison", role), role);
  constexpr std::array<std::string_view, 2> comparison_fields{
      "kind",
      "expected_sha256",
  };
  require_exact_fields(comparison, comparison_fields, role);
  if (field(comparison, "kind") != "exact_bytes" ||
      !digests.contains(field(comparison, "expected_sha256"))) {
    invalid_inventory();
  }
}

} // namespace

JsonValue::Array declared_common_selftest_rows(
    std::span<const std::byte> bytes,
    const ::kamerton::contracts::protocol::ArtifactReference &inventory) {
  // The caller supplies the selected shared object's identity, never an
  // identity derived from these bytes or from an observed engine answer.
  if (inventory.contract_id() !=
          ::kamerton::contracts::protocol::engine_protocol_contract_id ||
      inventory.media_type() != "application/json" ||
      inventory.byte_count() != std::to_string(bytes.size()) ||
      !is_lower_sha256(inventory.sha256()) ||
      cryptography::sha256_hex(bytes) != inventory.sha256()) {
    invalid_inventory();
  }
  auto document = parse_protocol_json(bytes);
  const auto canonical = canonicalize_protocol_json(document);
  if (canonical.size() != bytes.size() ||
      !std::equal(canonical.begin(), canonical.end(), bytes.begin())) {
    invalid_inventory();
  }
  const auto &object = require_object(document, role);
  if (field(object, "contract_id") !=
          ::kamerton::contracts::protocol::engine_protocol_contract_id ||
      field(object, "artifact_set_kind") != "selftest_fixture_inventory") {
    invalid_inventory();
  }
  require_generation_identity(required(object, "generation_identity", role));
  const auto digests = artifact_digests(object);
  const auto &rows = require_array(required(object, "common_rows", role), role);
  const auto &encodings =
      require_object(required(object, "common_output_encoding", role), role);
  if (rows.size() != common_identities.size() ||
      encodings.names.size() != common_identities.size()) {
    invalid_inventory();
  }
  for (std::size_t index = 0U; index < common_identities.size(); ++index) {
    const auto &identity = common_identities[index];
    validate_row(rows[index], identity, digests);
    if (field(encodings, identity.fixture) != identity.encoding) {
      invalid_inventory();
    }
  }
  auto &owned = std::get<JsonObject>(document.storage);
  for (std::size_t index = 0U; index < owned.names.size(); ++index) {
    if (owned.names[index] == "common_rows") {
      return std::get<JsonValue::Array>(std::move(owned.values[index].storage));
    }
  }
  invalid_inventory();
}

namespace {

constexpr std::array<std::string_view, 2> route_fixtures{
    "graph_case1a_forward_backward",
    "optimizer_apply_kat",
};

void validate_templates(const JsonValue::Array &templates,
                        const std::set<std::string> &digests) {
  constexpr std::array<std::string_view, 2> modes{"bf16", "fp32"};
  if (templates.size() != route_fixtures.size() * modes.size()) {
    invalid_inventory();
  }
  for (std::size_t index = 0U; index < templates.size(); ++index) {
    const auto &entry = require_object(templates[index], role);
    constexpr std::array<std::string_view, 2> entry_fields{
        "numeric_mode",
        "row",
    };
    require_exact_fields(entry, entry_fields, role);
    const auto &row = require_object(required(entry, "row", role), role);
    constexpr auto row_fields = std::to_array<std::string_view>({
        "fixture_id",
        "purpose",
        "contract_id",
        "input_sha256",
        "comparison",
    });
    require_exact_fields(row, row_fields, role);
    const auto fixture = route_fixtures[index / modes.size()];
    if (field(entry, "numeric_mode") != modes[index % modes.size()] ||
        field(row, "fixture_id") != fixture ||
        field(row, "purpose") != fixture ||
        field(row, "contract_id") !=
            ::kamerton::contracts::protocol::engine_protocol_contract_id ||
        !digests.contains(field(row, "input_sha256"))) {
      invalid_inventory();
    }
    const auto &comparison =
        require_object(required(row, "comparison", role), role);
    const std::array<std::string_view, 2> comparison_fields{
        "kind",
        index < modes.size() ? "comparisons" : "variants",
    };
    require_exact_fields(comparison, comparison_fields, role);
    if (field(comparison, "kind") != "numerical" ||
        require_array(required(comparison, comparison_fields.back(), role),
                      role)
            .empty()) {
      invalid_inventory();
    }
  }
}

[[nodiscard]] JsonValue expand_route_row(const JsonValue &source,
                                         const JsonValue &route) {
  // Clone retained declarations through the existing canonical JSON owner;
  // no expected tensor, tolerance group or optimizer step is reconstructed.
  auto expanded = parse_protocol_json(canonicalize_protocol_json(source));
  const auto route_bytes = canonicalize_protocol_json(route);
  const auto digest = cryptography::sha256_hex(route_bytes);
  auto &row = std::get<JsonObject>(expanded.storage);
  for (std::size_t index = 0U; index < row.names.size(); ++index) {
    if (row.names[index] == "fixture_id") {
      std::get<std::string>(row.values[index].storage) += "__" + digest;
    } else if (row.names[index] == "comparison") {
      auto &comparison = std::get<JsonObject>(row.values[index].storage);
      comparison.names.emplace_back("admitted_route");
      comparison.values.push_back(parse_protocol_json(route_bytes));
    }
  }
  return expanded;
}

} // namespace

std::vector<std::byte> expand_selftest_inventory(
    std::span<const std::byte> bytes,
    const ::kamerton::contracts::protocol::ArtifactReference &inventory,
    std::span<const JsonValue> routes) {
  // This authenticates the entire selected producer object before extraction.
  auto rows = declared_common_selftest_rows(bytes, inventory);
  const auto document = parse_protocol_json(bytes);
  const auto &object = require_object(document, role);
  const auto &templates =
      require_array(required(object, "route_templates", role), role);
  validate_templates(templates, artifact_digests(object));
  for (const auto &route : routes) {
    static_cast<void>(parse_requested_execution(route));
    const auto &execution = require_object(route, role);
    for (const auto &entry_value : templates) {
      const auto &entry = require_object(entry_value, role);
      if (field(entry, "numeric_mode") == field(execution, "compute_dtype")) {
        rows.push_back(expand_route_row(required(entry, "row", role), route));
      }
    }
  }
  std::ranges::sort(rows, [](const JsonValue &left, const JsonValue &right) {
    return field(require_object(left, role), "fixture_id") <
           field(require_object(right, role), "fixture_id");
  });
  return canonicalize_protocol_json({.storage = std::move(rows)});
}

} // namespace kamerton::contracts::protocol::detail
