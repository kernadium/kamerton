#include "doctest/doctest.h"

#include "protocol_json_test_support.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

#include "../../test/test_assertion_support.hpp"
#include "kamerton/contracts/protocol/content_identity.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/contracts/protocol/selftest_inventory.hpp"
#include "kamerton/contracts/protocol/training_state_residency.hpp"
#include "kamerton/cryptography/sha256.hpp"

namespace protocol = kamerton::contracts::protocol;

namespace {
namespace wire = protocol::detail;
using kamerton::contracts::protocol::test_support::mutable_field;

constexpr std::string_view owned_request =
    R"({"verb":"forward","request_id":"request-1","output_directory":"outputs","contract_id":"kamerton:engine_protocol:1.0","requested_execution":{"engine_id":"cpp_hip","backend_id":"cpu","provider_id":"project_owned_scalar","configuration_id":"cpp_hip_cpu_scalar_fp32","target_id":"cpu","device_id":"host_cpu","master_dtype":"fp32","compute_dtype":"fp32","accumulation_dtype":"fp32","storage_dtype":"fp32","materialization_permission":"forbid"},"allow_substitution":false,"configuration":{"threshold":1.0,"note":"\u20ac"},"inputs":[],"expected_outputs":[]})";

std::array<wire::JsonValue, 2U> residency_routes() {
  const auto document = wire::parse_protocol_json(
      std::as_bytes(std::span(owned_request.data(), owned_request.size())));
  const auto fp32 = wire::required(wire::require_object(document, "request"),
                                   "requested_execution", "request");
  auto bf16 = fp32;
  mutable_field(bf16, "configuration_id").storage =
      std::string("cpp_hip_cpu_scalar_bf16");
  mutable_field(bf16, "compute_dtype").storage = std::string("bf16");
  mutable_field(bf16, "storage_dtype").storage = std::string("bf16");
  return {fp32, bf16};
}
} // namespace

TEST_CASE("Should preserve every declared route when a two-route inventory "
          "reaches the backend-free production encoder") {
  // Given: the retained selftest inventory and two explicit canonical routes;
  // no engine-specific resource file, runtime, or math callback.
  const auto inventory =
      kamerton::test::read_bytes(KAMERTON_SELFTEST_INVENTORY_PATH);
  const auto routes = residency_routes();
  const protocol::ArtifactReference selected{
      "selftest_inventory",
      std::string(protocol::engine_protocol_contract_id),
      "application/json",
      "fixtures/inventory.json",
      std::to_string(inventory.size()),
      kamerton::cryptography::sha256_hex(inventory)};

  // When: the existing once-owned encoder expands the explicit two-route input.
  const auto roster =
      wire::expand_selftest_inventory(inventory, selected, routes);

  // Then: all eight canonical declaration rows match exactly, including their
  // unchanged numerical templates; no answers or route qualification are made.
  CHECK_FALSE(roster.empty());
  const auto document = wire::parse_protocol_json(roster);
  CHECK(wire::require_array(document, "complete declaration").size() == 8U);
  CHECK(wire::canonicalize_protocol_json(document) == roster);
}

TEST_CASE("Should retain opaque roster declarations when the family codec "
          "receives explicit complete execution values") {
  namespace wire = protocol::detail;
  // Given: independently selected retained declarations and caller-owned
  // execution values, with no engine or math callback in the codec.
  std::ifstream file(KAMERTON_SELFTEST_INVENTORY_PATH, std::ios::binary);
  REQUIRE(file.is_open());
  const std::vector<char> source{std::istreambuf_iterator<char>(file),
                                 std::istreambuf_iterator<char>()};
  const auto bytes = std::as_bytes(std::span(source));
  const protocol::ArtifactReference selected{
      "selftest_inventory",
      std::string(protocol::engine_protocol_contract_id),
      "application/json",
      "fixtures/inventory.json",
      std::to_string(bytes.size()),
      kamerton::cryptography::sha256_hex(bytes),
  };
  const auto request = wire::parse_protocol_json(
      std::as_bytes(std::span(owned_request.data(), owned_request.size())));
  const auto &execution =
      wire::required(wire::require_object(request, "request"),
                     "requested_execution", "request");
  const std::array routes{
      wire::parse_protocol_json(wire::canonicalize_protocol_json(execution))};
  // When: the once-owned representation authenticates and expands the rows.
  const auto roster = wire::expand_selftest_inventory(bytes, selected, routes);
  const auto document = wire::parse_protocol_json(roster);
  const auto &rows = wire::require_array(document, "roster");
  // Then: four common and both route declarations survive canonical bytes.
  REQUIRE(rows.size() == 6U);
  CHECK(wire::canonicalize_protocol_json(document) == roster);
  CHECK(wire::declared_common_selftest_rows(bytes, selected).size() == 4U);
  CHECK(wire::expand_selftest_inventory(bytes, selected, routes) == roster);
  std::uint32_t routed = 0U;
  for (const auto &row : rows) {
    const auto &comparison = wire::require_object(
        wire::required(wire::require_object(row, "row"), "comparison", "row"),
        "comparison");
    if (std::ranges::find(comparison.names,
                          std::string_view("admitted_route")) ==
        comparison.names.end()) {
      continue;
    }
    ++routed;
    CHECK(wire::canonicalize_protocol_json(
              wire::required(comparison, "admitted_route", "comparison")) ==
          wire::canonicalize_protocol_json(execution));
  }
  CHECK(routed == 2U);
  // Given: changed bytes under the independent selected declaration identity.
  auto substituted = std::vector<std::byte>(bytes.begin(), bytes.end());
  substituted.back() = std::byte{' '};
  // When: protocol::parse_request exercises the stated case inputs.
  // Then: typed representation refusal leaves engine classification open.
  CHECK_THROWS_AS(static_cast<void>(wire::expand_selftest_inventory(
                      substituted, selected, routes)),
                  wire::SelftestInventoryError);
}

TEST_CASE("Should reject a foreign namespace when authored inventory "
          "metadata is authenticated") {
  namespace wire = protocol::detail;
  // Given: a metadata-only negative control with a foreign namespace.
  // Only the current namespace is accepted; no alias exists.
  constexpr std::string_view metadata =
      R"({"artifact_set_kind":"selftest_fixture_inventory","contract_id":"foreign:engine_protocol:1.0"})";
  const auto inventory = std::as_bytes(std::span(metadata));
  const protocol::ArtifactReference selected{
      "selftest_inventory",
      std::string(protocol::engine_protocol_contract_id),
      "application/json",
      "negative-control/inventory.json",
      std::to_string(inventory.size()),
      kamerton::cryptography::sha256_hex(inventory)};

  // When: selected bytes authenticate, before generation or row extraction.
  // Then: the same namespace guard refuses without external CAS dependency.
  CHECK_THROWS_AS(static_cast<void>(
                      wire::declared_common_selftest_rows(inventory, selected)),
                  wire::SelftestInventoryError);
}

TEST_CASE(
    "Should canonicalize and own a request when JSON members are reordered") {
  // Given: the retained cpp_hip envelope control, with reordered and escaped
  // JSON.
  const auto bytes =
      std::as_bytes(std::span(owned_request.data(), owned_request.size()));
  // When: the one shared backend-free parser owns the request.
  const auto observed = protocol::parse_request(bytes);
  // Then: configuration and request identities retain their original checks.
  CHECK(observed.configuration_json() == "{\"note\":\"€\",\"threshold\":1}");
  CHECK(observed.sha256().size() == 64U);
  CHECK(observed.canonical_json().front() == std::byte{'{'});
}

TEST_CASE("Should reject a request when a decoded member name is duplicated") {
  // Given: the same valid envelope, with the retained duplicate contract key.
  std::string source(owned_request);
  source.insert(source.size() - 1U,
                ",\"contract_id\":\"kamerton:engine_protocol:1.0\"");
  const auto bytes = std::as_bytes(std::span(source.data(), source.size()));
  // When: protocol::parse_request exercises the stated case inputs.
  try {
    static_cast<void>(protocol::parse_request(bytes));
    FAIL("duplicate request key was admitted");
  } catch (const protocol::ProtocolError &error) {
    // Then: format refusal precedes construction and any engine dispatch.
    CHECK(error.code() == protocol::ProtocolErrorCode::invalid_json_format);
  }
}

TEST_CASE("Should canonicalize protocol JSON when equivalent wire spellings "
          "are parsed") {
  // Given: a noncanonical object with whitespace and an escaped member name.
  constexpr std::string_view input = R"( {"z":1,"\u0061":"value"} )";
  const auto bytes = std::as_bytes(std::span(input.data(), input.size()));

  // When: the wire parser and canonicalizer run without engine dispatch.
  const auto parsed = protocol::detail::parse_protocol_json(bytes);
  const auto canonical = protocol::detail::canonicalize_protocol_json(parsed);

  // Then: UTF-16 member ordering and numeric rendering are the shared format.
  const std::string text(reinterpret_cast<const char *>(canonical.data()),
                         canonical.size());
  CHECK(text == R"({"a":"value","z":1})");
}

TEST_CASE("Should reject duplicate member names when distinct spellings decode "
          "equally") {
  // Given: two wire spellings of the same decoded member name.
  constexpr std::string_view input = R"({"a":1,"\u0061":2})";
  const auto bytes = std::as_bytes(std::span(input.data(), input.size()));

  // When: the shared wire parser reads the duplicate member spellings.
  // Then: format admission refuses before a request DTO is constructed.
  CHECK_THROWS_AS(
      static_cast<void>(protocol::detail::parse_protocol_json(bytes)),
      protocol::ProtocolError);
}

namespace {

TEST_CASE("Should refuse unknown selectors when execution has eleven fields") {
  // Given: one complete mode-less requested execution, independent of hardware.
  const auto document = wire::parse_protocol_json(
      std::as_bytes(std::span(owned_request.data(), owned_request.size())));
  auto route = wire::required(wire::require_object(document, "request"),
                              "requested_execution", "request");
  // When: the production operation below consumes the stated input.
  // Then: every remaining field is retained by the closed DTO.
  CHECK(wire::require_object(route, "execution").names.size() == 11U);
  CHECK(wire::parse_requested_execution(route).target().configuration_id ==
        "cpp_hip_cpu_scalar_fp32");
  for (const std::string selector :
       {"unknown_selector_a", "unknown_selector_b"}) {
    auto mutated =
        wire::parse_protocol_json(wire::canonicalize_protocol_json(route));
    auto &object = std::get<wire::JsonObject>(mutated.storage);
    object.names.push_back(selector);
    object.values.push_back({.storage = std::string("unknown_value")});
    // Given: an execution object with eleven valid fields.
    // When: a request adds a selector outside that schema.
    // Then: parsing reports the unknown field.
    CHECK_THROWS_WITH_AS(
        static_cast<void>(wire::parse_requested_execution(mutated)),
        "requested_execution has an unknown or missing field",
        protocol::ProtocolError);
  }
}

TEST_CASE("Should declare only unassessed complete routes when residency "
          "capabilities compose") {
  // Given: reversed source routes and independently varied residency statuses.
  const auto routes = residency_routes();
  const std::array rows{
      protocol::TrainingStateResidencyRow{
          routes[1U], protocol::TrainingStateResidencyStatus::not_started},
      protocol::TrainingStateResidencyRow{
          routes[0U], protocol::TrainingStateResidencyStatus::implemented}};
  const auto residency = protocol::training_state_residency_json(rows, routes);
  const auto original = wire::canonicalize_protocol_json(residency);
  // When: the shared initial assessment follows that validated denominator.
  const auto assessment = protocol::unassessed_repeatability_json(residency);
  const auto &answers = wire::require_array(assessment, "repeatability");
  const auto &denominator = wire::require_array(residency, "residency");
  REQUIRE(answers.size() == 2U);
  for (std::size_t index = 0U; index < answers.size(); ++index) {
    const auto &answer = wire::require_object(answers[index], "assessment");
    // Then: exact route bytes/digest order are retained with no observation
    // claim.
    CHECK(answer.names.size() == 3U);
    CHECK(wire::require_string(
              wire::required(answer, "declaration", "assessment"),
              "declaration") == "repeatable");
    CHECK(wire::require_string(wire::required(answer, "status", "assessment"),
                               "status") == "not_assessed");
    CHECK(wire::canonicalize_protocol_json(
              wire::required(answer, "resolved_execution", "assessment")) ==
          wire::canonicalize_protocol_json(
              wire::required(wire::require_object(denominator[index], "row"),
                             "resolved_execution", "row")));
  }
  CHECK(wire::canonicalize_protocol_json(residency) == original);
  // Given: the independently constructed input above.
  // When: an unvalidated duplicate denominator is supplied instead.
  auto duplicate = wire::parse_protocol_json(original);
  auto &duplicated = std::get<wire::JsonValue::Array>(duplicate.storage);
  duplicated.push_back(wire::parse_protocol_json(
      wire::canonicalize_protocol_json(duplicated.front())));
  // Then: the existing denominator validation refuses, not a new assessment
  // gate.
  CHECK_THROWS_AS(
      static_cast<void>(protocol::unassessed_repeatability_json(duplicate)),
      protocol::ProtocolError);
}
} // namespace

TEST_CASE("Should retain every complete route when training residency is "
          "encoded in canonical digest order") {
  // Given: the complete FP32/BF16 route denominator with explicit source
  // status.
  const auto routes = residency_routes();
  const std::array rows{
      protocol::TrainingStateResidencyRow{
          routes[0U], protocol::TrainingStateResidencyStatus::implemented},
      protocol::TrainingStateResidencyRow{
          routes[1U], protocol::TrainingStateResidencyStatus::not_started}};
  // When: the residency record is encoded and decoded by the ordinary consumer.
  const auto encoded = protocol::training_state_residency_json(rows, routes);
  auto decoded = protocol::parse_training_state_residency(encoded, routes);
  // Then: every exact route and status survives, including an empty
  // denominator.
  REQUIRE(decoded.size() == 2U);
  for (const auto &row : decoded) {
    const auto execution =
        wire::parse_requested_execution(row.resolved_execution);
    CHECK(row.status ==
          (execution.data_types().compute == "fp32"
               ? protocol::TrainingStateResidencyStatus::implemented
               : protocol::TrainingStateResidencyStatus::not_started));
  }
  const std::array<wire::JsonValue, 0U> empty;
  CHECK(protocol::parse_training_state_residency(
            protocol::training_state_residency_json({}, empty), empty)
            .empty());
  const auto original = wire::canonicalize_protocol_json(routes.front());
  const auto retained = wire::canonicalize_protocol_json(encoded);
  mutable_field(decoded.front().resolved_execution, "device_id").storage =
      std::string("changed_copy_only");
  CHECK(wire::canonicalize_protocol_json(routes.front()) == original);
  CHECK(wire::canonicalize_protocol_json(encoded) == retained);
}

TEST_CASE("Should reject incomplete foreign or noncanonical training residency "
          "when the complete declared route denominator is required") {
  // Given: a valid two-route record and the exact declared denominator.
  const auto routes = residency_routes();
  const std::array rows{
      protocol::TrainingStateResidencyRow{
          routes[0U], protocol::TrainingStateResidencyStatus::implemented},
      protocol::TrainingStateResidencyRow{
          routes[1U], protocol::TrainingStateResidencyStatus::not_started}};
  const auto encoded = protocol::training_state_residency_json(rows, routes);
  // When: a mutated record reaches the ordinary residency consumer.
  const auto reject = [&](const wire::JsonValue &value) {
    // Then: each shape, status, order or route mutation receives a format
    // refusal.
    CHECK_THROWS_AS(static_cast<void>(protocol::parse_training_state_residency(
                        value, routes)),
                    protocol::ProtocolError);
  };
  auto missing = encoded;
  std::get<wire::JsonValue::Array>(missing.storage).pop_back();
  reject(missing);
  auto duplicate = encoded;
  auto &duplicate_rows = std::get<wire::JsonValue::Array>(duplicate.storage);
  duplicate_rows[1U] = duplicate_rows[0U];
  reject(duplicate);
  auto reordered = encoded;
  std::ranges::reverse(std::get<wire::JsonValue::Array>(reordered.storage));
  reject(reordered);
  for (const std::string_view status :
       {"not_applicable", "will_not", "no_evidence", "Implemented"}) {
    auto invalid_status = encoded;
    mutable_field(std::get<wire::JsonValue::Array>(invalid_status.storage)[0U],
                  "status")
        .storage = std::string(status);
    reject(invalid_status);
  }
  auto null_status = encoded;
  mutable_field(std::get<wire::JsonValue::Array>(null_status.storage)[0U],
                "status")
      .storage = nullptr;
  reject(null_status);
  auto foreign = encoded;
  auto &execution =
      mutable_field(std::get<wire::JsonValue::Array>(foreign.storage)[0U],
                    "resolved_execution");
  mutable_field(execution, "device_id").storage = std::string("foreign_device");
  reject(foreign);
  auto extra = encoded;
  auto &row = std::get<wire::JsonObject>(
      std::get<wire::JsonValue::Array>(extra.storage)[0U].storage);
  row.names.emplace_back("reason_code");
  row.values.push_back({.storage = std::string("not_a_hardware_fact")});
  reject(extra);
}

TEST_CASE("Should render distinct shortest decimals when adjacent binary64 "
          "values are written") {
  // Given: standard ECMAScript shortest-decimal regressions as exact bits.
  struct Vector {
    std::uint64_t bits;
    std::string_view expected;
  };
  constexpr std::array vectors{
      Vector{0x3e5fffffffffffffULL, "2.980232238769531e-8"},
      Vector{0x3e60000000000000ULL, "2.9802322387695312e-8"},
      Vector{0x3e60000000000001ULL, "2.980232238769532e-8"},
      Vector{0x040fffffffffffffULL, "4.104536801298376e-289"},
      Vector{0x0410000000000000ULL, "4.1045368012983762e-289"},
      Vector{0x0410000000000001ULL, "4.104536801298377e-289"}};
  for (const auto &vector : vectors) {
    CAPTURE(vector.bits);
    // When: both the shared number writer and protocol writer see those bits.
    const auto value = std::bit_cast<double>(vector.bits);
    const auto bytes = protocol::detail::canonicalize_protocol_json(
        {.storage =
             protocol::detail::JsonNumber{.lexeme = "", .value = value}});
    const std::string text(reinterpret_cast<const char *>(bytes.data()),
                           bytes.size());
    // Then: each neighbor retains its distinct shortest round-trippable form.
    CHECK(kamerton::configuration::detail::format_canonical_number(value) ==
          vector.expected);
    CHECK(text == vector.expected);
  }
}

TEST_CASE("Should preserve content identity when artifact paths are omitted") {
  // Given: a canonical artifact reference at an ordinary declared path.
  const protocol::ArtifactReference reference(
      "parameters", "kamerton:tensorpack:1.0",
      "application/vnd.kamerton.tensorpack.v1", "inputs/parameters.tpk", "128",
      std::string(64U, 'a'));
  // When: the path-free content projection is encoded and parsed directly.
  const auto content = protocol::content_identity(reference);
  const auto json = protocol::content_identity_json(content);
  // Then: only the five content fields survive; path is neither needed nor
  // made.
  CHECK(protocol::parse_content_identity(json) == content);
  CHECK(protocol::detail::require_object(json, "content").names.size() == 5U);
}
