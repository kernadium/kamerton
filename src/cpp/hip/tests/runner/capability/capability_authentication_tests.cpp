#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "../../../../test/protocol_json_test_support.hpp"
#include "capability_report_test_support.hpp"

// The capabilities reader below authenticate_report: the RFC 6901 pointer
// that joins every evidence reference, and each refusal of the four-field
// result that a composed report never exercises (reported cache capacities,
// not-applicable fact slots, and single-field reference, key and row
// defects), each reached with its exact output-set-mismatch message.

namespace {
using namespace kamerton::hip::runner::capability_report_test_support;
namespace native = kamerton::hip::engine::test_support;
using detail::JsonObject;

[[nodiscard]] JsonValue parsed(std::string_view text) {
  return ::kamerton::test::parse_protocol_json_text(text);
}

TEST_CASE("Should refuse resident implementation when the executed capability "
          "predicate failed") {
  // Given: the native capability writer receives a nonaffirmative executed
  // observation.
  const auto request = capability::device_capabilities_request();
  auto observed = capability::observation();
  auto rows = detail::declared_training_state_residency();
  for (auto &row : std::get<JsonValue::Array>(rows.storage)) {
    member(row, "status").storage = std::string("not_started");
  }
  observed.resident_forward_sequence = detail::canonicalize_protocol_json(rows);
  const auto valid = injected_capabilities(observed);
  auto report = detail::parse_protocol_json(valid.report_bytes());
  auto &capabilities = member(report, "capabilities");
  // When: the published row is planted to claim implementation instead.
  member(element(member(capabilities, "resident_forward_sequence"), 0U),
         "status")
      .storage = std::string("implemented");
  // Then: the existing native report verifier refuses disagreement with actual
  // probe evidence.
  CHECK_THROWS_WITH_AS(
      detail::validate_capabilities_result(capabilities, request,
                                           valid.outputs()),
      "resident forward advertisement differs from its executed probe",
      runner::RunnerError);
}

/** The pointer target rendered canonically, or "null pointer". */
[[nodiscard]] std::string resolved_text(const JsonValue &document,
                                        std::string_view pointer) {
  const auto *target = detail::resolve_json_pointer(document, pointer);
  if (target == nullptr) {
    return "null pointer";
  }
  return ::kamerton::test::text_of(detail::canonicalize_protocol_json(*target));
}

struct CapabilitiesEdit final {
  std::string_view case_id;
  std::function<void(JsonValue &)> edit;
  std::string_view message;
};

/** Runs every edit on a fresh copy of the composed capabilities result and
 * requires its exact reader outcome ("admitted" when nothing refuses). */
void check_edits(std::span<const CapabilitiesEdit> edits,
                 const detail::DeviceRouteObservation &observed =
                     capability::observation()) {
  const auto request = capability::device_capabilities_request();
  const auto valid = injected_capabilities(observed);
  const auto report = detail::parse_protocol_json(valid.report_bytes());
  for (const auto &edit : edits) {
    CAPTURE(edit.case_id);
    auto capabilities = member(report, "capabilities");
    edit.edit(capabilities);
    std::string refusal = "admitted";
    try {
      detail::validate_capabilities_result(capabilities, request,
                                           valid.outputs());
    } catch (const runner::RunnerError &error) {
      refusal = error.code() == runner::RunnerErrorCode::output_set_mismatch
                    ? error.what()
                    : "another refusal code";
    }
    CAPTURE(refusal);
    native::expect(refusal == edit.message, "capabilities refusal differs");
  }
}

[[nodiscard]] JsonValue &topology(JsonValue &capabilities) {
  return member(element(member(capabilities, "device_rows"), 0U), "topology");
}

[[nodiscard]] JsonValue &l1_capacity(JsonValue &capabilities) {
  return member(member(member(topology(capabilities), "cache_hierarchy"), "l1"),
                "capacity");
}

[[nodiscard]] JsonValue &bf16_reference(JsonValue &capabilities) {
  auto &rows = std::get<JsonValue::Array>(
      member(capabilities, "predicate_rows").storage);
  for (auto &row : rows) {
    if (std::get<std::string>(member(row, "predicate_id").storage) ==
        bf16_present_predicate) {
      return member(row, "evidence_reference");
    }
  }
  throw std::runtime_error("fixture predicate row is absent");
}

/** A reported l1 capacity carrying `value` and the slot's own runtime-query
 * reference (which resolves to not_exposed, never to a capacity). */
[[nodiscard]] std::function<void(JsonValue &)>
reported_capacity(std::string_view value) {
  return [value](JsonValue &capabilities) {
    auto &slot = l1_capacity(capabilities);
    const auto provenance = member(slot, "non_exposure_evidence");
    JsonObject reported;
    reported.names = {"slot_state", "value", "provenance"};
    reported.values.push_back({.storage = std::string("reported")});
    reported.values.push_back(parsed(value));
    reported.values.push_back(provenance);
    slot = {.storage = std::move(reported)};
  };
}

/** A not-applicable l1 capacity from its canonical JSON text. */
[[nodiscard]] std::function<void(JsonValue &)>
not_applicable(std::string text) {
  return [text = std::move(text)](JsonValue &capabilities) {
    l1_capacity(capabilities) = parsed(text);
  };
}

[[nodiscard]] std::string route_slot(std::string_view reason,
                                     std::string_view predicate,
                                     std::string_view value) {
  return R"({"reason_code":")" + std::string(reason) +
         R"(","route_predicate":{"predicate_id":")" + std::string(predicate) +
         R"(","predicate_value":)" + std::string(value) +
         R"(},"slot_state":"not_applicable"})";
}

[[nodiscard]] std::function<void(JsonValue &)>
bf16_reference_field(std::string_view field, std::string_view value) {
  return [field, value](JsonValue &capabilities) {
    member(bf16_reference(capabilities), field) = parsed(value);
  };
}

TEST_CASE("Should resolve RFC 6901 pointers exactly and refuse every "
          "malformed token when capability evidence is joined") {
  // Given: a document with escaped member names, an empty member name, an
  // eleven-element array and a nested scalar.
  const auto document =
      parsed(R"({"":3,"a/b":1,"list":[10,11,12,13,14,15,16,17,18,19,20],)"
             R"("m~n":2,"x":{"y":[true]}})");
  const std::array<std::array<std::string_view, 2U>, 19U> cases{{
      {"/a~1b", "1"},
      {"/m~0n", "2"},
      {"/", "3"},
      {"/list/0", "10"},
      {"/list/10", "20"},
      {"/x/y/0", "true"},
      {"a", "null pointer"},
      {"/m~2n", "null pointer"},
      {"/m~", "null pointer"},
      {"/missing", "null pointer"},
      {"/x/missing/0", "null pointer"},
      {"/list/01", "null pointer"},
      {"/list/", "null pointer"},
      {"/list/1a", "null pointer"},
      {"/list/11", "null pointer"},
      {"/list/999999999999999999", "null pointer"},
      {"/list/1000000000000000000", "null pointer"},
      {"/x/y/0/z", "null pointer"},
      {"/list/-1", "null pointer"},
  }};
  // When: detail::resolve_json_pointer exercises the stated case inputs.
  // Then: the empty pointer is the document itself and every other
  // pointer reaches exactly its target or nothing.
  CHECK(detail::resolve_json_pointer(document, "") == &document);
  for (const auto &[pointer, expected] : cases) {
    CAPTURE(pointer);
    native::expect(resolved_text(document, pointer) == expected,
                   "pointer resolution differs");
  }
}

TEST_CASE("Should refuse a reported cache capacity unless it is a canonical "
          "capacity joined to its own evidence when given the l1 capacity slot "
          "rewritten as reported with each defect") {
  // Given: the l1 capacity slot rewritten as reported with each defect.
  const std::array<CapabilitiesEdit, 8U> edits{{
      {.case_id = "not_an_object",
       .edit = reported_capacity(R"("4096")"),
       .message = "capacity must be an object"},
      {.case_id = "missing_field",
       .edit = reported_capacity(
           R"({"bytes_per_instance":"4096","instance_count":"1"})"),
       .message = "capacity has an unknown or missing field"},
      {.case_id = "unknown_field",
       .edit = reported_capacity(R"({"bytes_per_instance":"4096",)"
                                 R"("instance_count":"1","scope":"cu"})"),
       .message = "capacity has unknown field scope"},
      {.case_id = "bytes_not_text",
       .edit = reported_capacity(R"({"bytes_per_instance":4096,)"
                                 R"("instance_count":"1",)"
                                 R"("sharing_scope_id":"cu"})"),
       .message = "bytes must be a string"},
      {.case_id = "bytes_not_canonical",
       .edit = reported_capacity(R"({"bytes_per_instance":"04096",)"
                                 R"("instance_count":"1",)"
                                 R"("sharing_scope_id":"cu"})"),
       .message = "reported capacity is not canonical"},
      {.case_id = "count_zero",
       .edit = reported_capacity(R"({"bytes_per_instance":"4096",)"
                                 R"("instance_count":"0",)"
                                 R"("sharing_scope_id":"cu"})"),
       .message = "reported capacity is not canonical"},
      {.case_id = "scope_empty",
       .edit = reported_capacity(R"({"bytes_per_instance":"4096",)"
                                 R"("instance_count":"1",)"
                                 R"("sharing_scope_id":""})"),
       .message = "capability text must be nonempty"},
      {.case_id = "evidence_is_not_the_capacity",
       .edit = reported_capacity(R"({"bytes_per_instance":"4096",)"
                                 R"("instance_count":"1",)"
                                 R"("sharing_scope_id":"cu"})"),
       .message = "capability evidence pointer does not resolve to the "
                  "reported value"},
  }};
  // When: check_edits exercises the stated case inputs.
  // Then: each defect is refused with its exact message.
  check_edits(edits);
}

TEST_CASE("Should admit a not-applicable fact slot only when it names a "
          "false registered device predicate and its reason") {
  // Given: a bound failed BF16 witness and an independently unclaimed FP32 row.
  const std::string false_present(bf16_present_predicate);
  const std::string unclaimed_present =
      "cpp_hip.rocm_hip.hipblaslt.fp32.type_present";
  const auto *registration =
      detail::find_capability_registration(false_present);
  REQUIRE(registration != nullptr);
  const std::string reason(registration->unsupported_reason_code);
  const std::string refused =
      "not-applicable fact slot does not name its false route predicate";
  const std::array<CapabilitiesEdit, 12U> edits{{
      {.case_id = "bound_false_control",
       .edit = not_applicable(route_slot(reason, false_present, "false")),
       .message = "admitted"},
      {.case_id = "unsupported_state",
       .edit = not_applicable(R"({"slot_state":"estimated"})"),
       .message = "fact slot state is unsupported"},
      {.case_id = "state_not_text",
       .edit = not_applicable(R"({"slot_state":7})"),
       .message = "slot_state must be a string"},
      {.case_id = "missing_route",
       .edit = not_applicable(
           R"({"reason_code":"r","slot_state":"not_applicable"})"),
       .message = "fact slot has an unknown or missing field"},
      {.case_id = "route_not_an_object",
       .edit = not_applicable(R"({"reason_code":"r","route_predicate":"p",)"
                              R"("slot_state":"not_applicable"})"),
       .message = "route_predicate must be an object"},
      {.case_id = "route_missing_value",
       .edit = not_applicable(
           R"({"reason_code":"r","route_predicate":{"predicate_id":"p"},)"
           R"("slot_state":"not_applicable"})"),
       .message = "route_predicate has an unknown or missing field"},
      {.case_id = "unregistered_predicate",
       .edit = not_applicable(route_slot(reason, "cpp_hip.unknown", "false")),
       .message = refused},
      {.case_id = "host_route_predicate",
       .edit = not_applicable(route_slot(
           reason,
           "cpp_hip.cpu_scalar.project_owned_scalar.target_identity_observed",
           "false")),
       .message = refused},
      {.case_id = "true_device_predicate",
       .edit =
           not_applicable(route_slot(reason, device_target_predicate, "false")),
       .message = refused},
      {.case_id = "claimed_true",
       .edit = not_applicable(route_slot(reason, false_present, "true")),
       .message = refused},
      {.case_id = "another_reason",
       .edit =
           not_applicable(route_slot("another_reason", false_present, "false")),
       .message = refused},
      {.case_id = "unclaimed_is_not_a_false_predicate",
       .edit = not_applicable(route_slot(reason, unclaimed_present, "false")),
       .message = refused},
  }};
  // When: check_edits exercises the stated case inputs.
  // Then: only a proven false admits; independent value/reason defects fire.
  auto observed = capability::observation();
  observed.bf16_known_answer.observed_words = {0x3f800000U, 0x3f800000U};
  check_edits(edits, observed);
}

TEST_CASE("Should refuse an evidence reference, device key or predicate row "
          "that differs from the published evidence in one field when given "
          "single-field defects of the bf16 presence reference, the device row "
          "key and the first predicate row") {
  // Given: single-field defects of the bf16 presence reference, the device
  // row key and the first predicate row.
  const std::string unauthenticated =
      "capability reference does not authenticate the published evidence";
  const std::string exit_code =
      "capability producer exit code must be integer zero";
  const std::string target =
      "device row target identity is not the requested device";
  const std::string rows =
      "predicate rows are unregistered, repeated or out of order";
  const auto first_row_identity = [](std::string_view identity) {
    return [identity](JsonValue &capabilities) {
      member(element(member(capabilities, "predicate_rows"), 0U),
             "predicate_id") = {.storage = std::string(identity)};
    };
  };
  const std::array<CapabilitiesEdit, 16U> edits{{
      {.case_id = "evidence_path",
       .edit = bf16_reference_field("evidence_path", R"("outputs/other.json")"),
       .message = unauthenticated},
      {.case_id = "evidence_media_type",
       .edit = bf16_reference_field("evidence_media_type", R"("text/plain")"),
       .message = unauthenticated},
      {.case_id = "evidence_byte_count",
       .edit = bf16_reference_field("evidence_byte_count", R"("1")"),
       .message = unauthenticated},
      {.case_id = "exit_code_one",
       .edit = bf16_reference_field("producer_exit_code", "1"),
       .message = exit_code},
      {.case_id = "exit_code_text",
       .edit = bf16_reference_field("producer_exit_code", R"("0")"),
       .message = exit_code},
      {.case_id = "producer_identity",
       .edit = bf16_reference_field(
           "producer_identity_sha256",
           R"("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")"),
       .message = "capability reference names another producer identity"},
      {.case_id = "argv_empty",
       .edit = bf16_reference_field("producer_argv", "[]"),
       .message = "producer_argv must be nonempty"},
      {.case_id = "argv_empty_argument",
       .edit = bf16_reference_field("producer_argv", R"(["engine",""])"),
       .message = "capability text must be nonempty"},
      {.case_id = "argv_other_producer",
       .edit = bf16_reference_field("producer_argv", R"(["engine"])"),
       .message = "capability references name different producers"},
      {.case_id = "provenance_class",
       .edit = bf16_reference_field("provenance_class", R"("compile_target")"),
       .message = "capability reference has another provenance class"},
      {.case_id = "executed_device",
       .edit = bf16_reference_field("executed_device_identity", "{}"),
       .message = "runtime-query reference does not bind its query and device"},
      {.case_id = "target_scheme",
       .edit =
           [](JsonValue &capabilities) {
             member(member(element(member(capabilities, "device_rows"), 0U),
                           "target_identity"),
                    "scheme") = {.storage = std::string("pci_id")};
           },
       .message = target},
      {.case_id = "target_value",
       .edit =
           [](JsonValue &capabilities) {
             member(member(element(member(capabilities, "device_rows"), 0U),
                           "target_identity"),
                    "value") = {.storage = std::string("gfx1100")};
           },
       .message = target},
      {.case_id = "unregistered_row",
       .edit = first_row_identity("cpp_hip.unknown"),
       .message = rows},
      {.case_id = "host_route_row",
       .edit = first_row_identity(
           "cpp_hip.cpu_scalar.project_owned_scalar.target_identity_observed"),
       .message = rows},
      {.case_id = "denominator",
       .edit =
           [](JsonValue &capabilities) {
             member(capabilities, "dtype_denominator_id") = {
                 .storage = std::string("other.contract")};
           },
       .message = "capabilities binds another dtype denominator"},
  }};
  // When: detail::parse_protocol_json exercises the stated case inputs.
  // Then: each defect is refused with its exact message.
  check_edits(edits);
}

TEST_CASE("Should refuse a capabilities result when the evidence artifact "
          "is not the one published output") {
  // Given: the valid result read against no published outputs.
  const auto request = capability::device_capabilities_request();
  const auto valid = injected_capabilities(capability::observation());
  const auto report = detail::parse_protocol_json(valid.report_bytes());
  std::string refusal = "admitted";
  // When: the reader authenticates it.
  try {
    detail::validate_capabilities_result(member(report, "capabilities"),
                                         request, {});
  } catch (const runner::RunnerError &error) {
    refusal = error.what();
  }
  // Then: the evidence join is refused before any field is read.
  CHECK(refusal == "capabilities publishes exactly its evidence artifact");
}

} // namespace
