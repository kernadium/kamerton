#include "kamerton/contracts/protocol/training_state_residency.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <string>
#include <utility>

#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::contracts::protocol {
namespace {
namespace wire = detail;

[[noreturn]] void invalid() {
  throw ProtocolError(
      ProtocolErrorCode::invalid_request_schema,
      "training residency differs from its closed route denominator");
}

std::string route_digest(const wire::JsonValue &route) {
  static_cast<void>(wire::parse_requested_execution(route));
  return cryptography::sha256_hex(wire::canonicalize_protocol_json(route));
}

std::string_view status_name(TrainingStateResidencyStatus status) {
  switch (status) {
  case TrainingStateResidencyStatus::implemented:
    return "implemented";
  case TrainingStateResidencyStatus::not_started:
    return "not_started";
  }
  invalid();
}
} // namespace

std::vector<TrainingStateResidencyRow> parse_training_state_residency(
    const wire::JsonValue &value,
    std::span<const wire::JsonValue> admitted_routes) {
  std::map<std::string, std::vector<std::byte>, std::less<>> expected;
  for (const auto &route : admitted_routes) {
    if (!expected
             .emplace(route_digest(route),
                      wire::canonicalize_protocol_json(route))
             .second) {
      invalid();
    }
  }
  const auto &rows = wire::require_array(value, "training residency");
  if (rows.size() != expected.size()) {
    invalid();
  }
  std::vector<TrainingStateResidencyRow> result;
  std::string previous;
  constexpr std::array fields{
      std::string_view{"resolved_execution"},
      std::string_view{"status"},
  };
  for (const auto &row : rows) {
    const auto &object = wire::require_object(row, "training residency row");
    wire::require_exact_fields(object, fields, "training residency row");
    const auto &route =
        wire::required(object, "resolved_execution", "residency");
    const auto digest = route_digest(route);
    const auto found = expected.find(digest);
    if (digest <= previous || found == expected.end() ||
        wire::canonicalize_protocol_json(route) != found->second) {
      invalid();
    }
    const auto &status = wire::require_string(
        wire::required(object, "status", "residency"), "residency status");
    if (status != "implemented" && status != "not_started") {
      invalid();
    }
    result.push_back({
        .resolved_execution =
            wire::parse_protocol_json(wire::canonicalize_protocol_json(route)),
        .status = status == "implemented"
                      ? TrainingStateResidencyStatus::implemented
                      : TrainingStateResidencyStatus::not_started,
    });
    previous = digest;
  }
  return result;
}

wire::JsonValue training_state_residency_json(
    std::span<const TrainingStateResidencyRow> rows,
    std::span<const wire::JsonValue> admitted_routes) {
  wire::JsonValue::Array result;
  for (const auto &row : rows) {
    // The closed execution DTO has string fields only. Preserve main's
    // canonical codec clone and independent caller-owned input; no numerical
    // lexeme, unknown field or object-order authority is lost by this copy.
    wire::JsonObject record;
    record.names.emplace_back("resolved_execution");
    record.values.push_back(wire::parse_protocol_json(
        wire::canonicalize_protocol_json(row.resolved_execution)));
    record.names.emplace_back("status");
    record.values.push_back({.storage = std::string(status_name(row.status))});
    result.push_back({.storage = std::move(record)});
  }
  std::ranges::sort(result, [](const auto &left, const auto &right) {
    const auto route = [](const auto &row) -> const wire::JsonValue & {
      return wire::required(wire::require_object(row, "residency row"),
                            "resolved_execution", "residency row");
    };
    return route_digest(route(left)) < route_digest(route(right));
  });
  wire::JsonValue encoded{.storage = std::move(result)};
  static_cast<void>(parse_training_state_residency(encoded, admitted_routes));
  return encoded;
}
wire::JsonValue
unassessed_repeatability_json(const wire::JsonValue &training_state_residency) {
  std::vector<wire::JsonValue> routes;
  for (const auto &row :
       wire::require_array(training_state_residency, "training residency")) {
    routes.push_back(wire::parse_protocol_json(wire::canonicalize_protocol_json(
        wire::required(wire::require_object(row, "residency row"),
                       "resolved_execution", "residency row"))));
  }
  const auto rows =
      parse_training_state_residency(training_state_residency, routes);
  wire::JsonValue::Array result;
  for (const auto &row : rows) {
    wire::JsonObject record;
    record.names = {"declaration", "resolved_execution", "status"};
    record.values.push_back({.storage = std::string("repeatable")});
    record.values.push_back(wire::parse_protocol_json(
        wire::canonicalize_protocol_json(row.resolved_execution)));
    record.values.push_back({.storage = std::string("not_assessed")});
    result.push_back({.storage = std::move(record)});
  }
  return {.storage = std::move(result)};
}
} // namespace kamerton::contracts::protocol
