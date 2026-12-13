#include "capability_authentication_internal.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kamerton::hip::runner::detail {
namespace {} // namespace

inline namespace authentication_internal {

void validate_device_key(
    const JsonObject &row,
    const ::kamerton::contracts::protocol::RunnerRequest &request,
    EvidenceContext &context) {
  const auto &execution = request.requested_execution();
  const auto &target = require_object(
      required(row, "target_identity", "device row"), "target_identity");
  constexpr std::array<std::string_view, 2U> target_fields{"scheme", "value"};
  require_exact_fields(target, target_fields, "target_identity");
  const auto &architecture =
      nonempty(required(target, "value", "target_identity"), "target value");
  constexpr std::string_view target_scheme = "hip_gcn_arch_name";
  context.provider_route_id = bf16_provider_route_id;
  const DeviceRouteObservation observed{
      .device =
          RuntimeDeviceObservation{
              .device_ordinal = 0U,
              .device_name = {},
              .architecture = architecture,
              // Not part of this key: an authenticated capability row
              // names its device by architecture only.
              .compute_unit_count = 0U,
              .wave_width = 0U,
              .shared_memory_per_block = 0U,
              .target_scheme = std::string(target_scheme),
          },
      .admission = {},
      .compiled_offload_architectures = {},
  };
  require(require_string(required(target, "scheme", "target_identity"),
                         "scheme") == target_scheme &&
              target_identity_observed(observed, execution.target().device_id),
          "device row target identity is not the requested device");
  JsonObject key;
  constexpr std::array<std::string_view, 4U> identity_fields{
      "engine_id",
      "backend_id",
      "provider_id",
      "device_id",
  };
  const std::array<std::string_view, 4U> requested{
      execution.target().engine_id,
      execution.target().backend_id,
      execution.target().provider_id,
      execution.target().device_id,
  };
  for (std::size_t index = 0U; index < identity_fields.size(); ++index) {
    require(require_string(required(row, identity_fields.at(index), "device"),
                           "device key") == requested.at(index),
            "device row key is not the requested execution");
    key.names.emplace_back(identity_fields.at(index));
    key.values.push_back(text(requested.at(index)));
  }
  JsonObject identity;
  identity.names = {"scheme", "value"};
  identity.values.push_back(text(target_scheme));
  identity.values.push_back(text(architecture));
  context.target_identity =
      canonicalize_protocol_json({.storage = std::move(identity)});
  key.names.emplace_back("target_identity");
  key.values.push_back(parse_protocol_json(context.target_identity));
  context.device_key = canonicalize_protocol_json({.storage = std::move(key)});
  require(same_json(required(require_object(context.document, "evidence"),
                             "device_key", "evidence"),
                    context.device_key),
          "capability evidence names another device key");
}

void validate_dtype_rows(
    const JsonValue &value,
    const std::map<std::string, contracts::CapabilityAnswer, std::less<>> &rows,
    std::string_view provider_route_id) {
  const auto &dtypes = require_array(value, "dtype_capabilities");
  require(dtypes.size() == dtype_denominator.size(),
          "dtype capabilities differ from the denominator");
  constexpr std::array<std::string_view, 3U> kinds{
      type_present_kind,
      library_accelerated_kind,
      native_matrix_core_kind,
  };
  for (std::size_t index = 0U; index < dtypes.size(); ++index) {
    const auto &row = require_object(dtypes[index], "dtype row");
    constexpr std::array<std::string_view, 4U> fields{
        "dtype",
        "type_present",
        "library_accelerated",
        "native_matrix_core_on_this_device",
    };
    require_exact_fields(row, fields, "dtype row");
    require(require_string(required(row, "dtype", "dtype row"), "dtype") ==
                dtype_denominator.at(index),
            "dtype capabilities are out of denominator order");
    for (const auto kind : kinds) {
      const auto &registration = capability_registration(
          provider_route_id, dtype_denominator.at(index), kind);
      const auto found = rows.find(registration.predicate_id);
      require(found != rows.end() &&
                  require_dtype_capability_answer(
                      required(row, kind, "dtype row")) == found->second,
              "dtype capability disagrees with its predicate row");
    }
  }
}

/** Validates every predicate row and returns its values by identity. */
[[nodiscard]] std::map<std::string, contracts::CapabilityAnswer, std::less<>>
validate_predicate_rows(const JsonValue &value, EvidenceContext &context) {
  const auto &rows = require_array(value, "predicate_rows");
  std::map<std::string, contracts::CapabilityAnswer, std::less<>> values;
  std::string previous;
  const auto key_value = parse_protocol_json(context.device_key);
  const auto &key = require_object(key_value, "device key");
  for (const auto &entry : rows) {
    const auto &row = require_object(entry, "predicate row");
    constexpr std::array<std::string_view, 8U> fields{
        "engine_id",       "backend_id",         "provider_id",
        "device_id",       "target_identity",    "predicate_id",
        "predicate_value", "evidence_reference",
    };
    for (std::size_t index = 0U; index < key.names.size(); ++index) {
      require(same_json(required(row, key.names[index], "predicate row"),
                        key.values[index]),
              "predicate row names another device");
    }
    const auto &identity =
        nonempty(required(row, "predicate_id", "predicate row"), "predicate");
    const auto *registration = find_capability_registration(identity);
    require(registration != nullptr &&
                registration->provider_route_id == context.provider_route_id &&
                identity > previous,
            "predicate rows are unregistered, repeated or out of order");
    previous = identity;
    const auto &predicate = required(row, "predicate_value", "predicate row");
    const bool dtype_question =
        (registration->dtype == "bf16" || registration->dtype == "fp32") &&
        (registration->predicate_kind == type_present_kind ||
         registration->predicate_kind == library_accelerated_kind ||
         registration->predicate_kind == native_matrix_core_kind);
    const auto answer =
        dtype_question ? require_dtype_capability_answer(predicate)
                       : contracts::capability_answer(
                             require_boolean(predicate, "predicate_value"));
    values.emplace(identity, answer);
    if (answer == contracts::CapabilityAnswer::not_claimed) {
      constexpr std::array<std::string_view, 9U> unclaimed_fields{
          "engine_id",       "backend_id",         "provider_id",
          "device_id",       "target_identity",    "predicate_id",
          "predicate_value", "evidence_reference", "missing_proof",
      };
      require_exact_fields(row, unclaimed_fields, "unclaimed dtype predicate");
      require(is_null(required(row, "evidence_reference", "predicate row")),
              "unclaimed predicate must not fabricate evidence");
      const auto &missing = nonempty(
          required(row, "missing_proof", "predicate row"), "missing proof");
      require(missing.find_first_not_of(" \t\r\n") != std::string::npos,
              "missing proof must name an actual proof gap");
      continue;
    }
    require_exact_fields(row, fields, "predicate row");
    validate_reference(required(row, "evidence_reference", "predicate row"),
                       {
                           .evaluation = registration->evaluation,
                           .value = &predicate,
                           .query_id = runtime_query_id(identity),
                           .predicate_id = identity,
                       },
                       context);
  }
  const auto registered =
      std::ranges::count(capability_registrations(), context.provider_route_id,
                         &CapabilityRegistration::provider_route_id);
  require(std::cmp_equal(values.size(), registered),
          "predicate rows omit a registered device predicate");
  const auto target =
      values.find(capability_registration(context.provider_route_id, "",
                                          target_identity_observed_kind)
                      .predicate_id);
  require(target != values.end() &&
              target->second == contracts::CapabilityAnswer::proven_true,
          "a published device row requires its observed target identity");
  return values;
}

} // namespace authentication_internal

} // namespace kamerton::hip::runner::detail
