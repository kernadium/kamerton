// source-exception: rules=SOURCE_MODULE_SIZE; reason=One report; owner=HIP
// One authenticated report fixture joins request and output identities,
// canonical bytes, failure records and ordered train-step provenance mutations.
// Splitting this fixture would duplicate its shared setup or separate coupled
// authority and exact-store assertions.
#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../../test/protocol_json_test_support.hpp"
#include "../../source/runner/application/application_internal.hpp"
#include "../../source/runner/runner_internal.hpp"
#include "../engine/engine_test_support.hpp"
#include "kamerton/hip/runner/publication.hpp"
#include "kamerton/hip/runner/runner_error.hpp"
#include "report_surgery.hpp"
#include "runner_test_support.hpp"

// The report reader authenticate_report on synthetic results: exit-code and
// identity joins, input/output/declaration bindings, the outcome payloads,
// the state provenance of every optimizer-state consumer, and the closed
// train step records, each defect reached with its exact output-set-mismatch
// message ("admitted" names the controls that must pass).

namespace {
namespace detail = kamerton::hip::runner::detail;
namespace native = kamerton::hip::engine::test_support;
namespace runner = kamerton::hip::runner;
namespace support = runner::test_support;
namespace surgery = runner::report_surgery;
using detail::JsonValue;
using surgery::element;
using surgery::member;

TEST_CASE("Should retain exit three and atomic refusal when nonfinite "
          "reports authenticate") {
  namespace wire = kamerton::contracts::protocol::detail;
  // Given: the ordinary nonfinite outcome, without any route/mode distinction.
  const std::string text =
      R"({"capabilities":null,"error":{"message":"observed NaN","reason_code":"non_finite"},"exit_code":3,"outputs":[],"refusal":null,"status":"non_finite","verb":"forward"})";
  auto document = wire::parse_protocol_json(
      std::as_bytes(std::span(text.data(), text.size())));
  auto &record = std::get<wire::JsonObject>(document.storage);
  // When: the production operation below consumes the stated input.
  // Then: the actual report producer spelling and reader agree on exit 3.
  CHECK(kamerton::hip::runner::status(3U) == "non_finite");
  CHECK(kamerton::hip::runner::detail::validate_report_outcome(record) == 3U);
  const auto position = std::ranges::find(record.names, "outputs");
  const auto index = static_cast<std::size_t>(position - record.names.begin());
  std::get<wire::JsonValue::Array>(record.values[index].storage)
      .push_back({.storage = nullptr});
  // Given: the independently constructed input above.
  // When: the production admission reads that input.
  // Then: a failed report still cannot publish even one output
  // artifact.
  CHECK_THROWS_AS(
      static_cast<void>(
          kamerton::hip::runner::detail::validate_report_outcome(record)),
      kamerton::hip::runner::RunnerError);
}

using Edit = std::function<void(JsonValue &)>;

[[nodiscard]] JsonValue parsed(std::string_view text) {
  return ::kamerton::test::parse_protocol_json_text(text);
}

[[nodiscard]] std::string digest(char digit) { return std::string(64U, digit); }

/** One request input: an artifact of the named role. */
[[nodiscard]] std::string input_json(std::string_view name) {
  return R"({"byte_count":"2","contract_id":"kamerton:test_input:1.0",)"
         R"("media_type":"application/json","name":")" +
         std::string(name) + R"(","path":"inputs/)" + std::string(name) +
         R"(.json","sha256":")" + digest('c') + R"("})";
}

/** The request of `verb` declaring the result output and these inputs, with
 * `replace` applied once to its JSON text first. */
[[nodiscard]] ::kamerton::contracts::protocol::RunnerRequest
request_of(std::string_view verb, std::string_view inputs = "[]",
           std::pair<std::string_view, std::string_view> replace = {}) {
  auto json = support::request_json(verb, true);
  const std::string empty = R"("inputs":[])";
  json.replace(json.find(empty), empty.size(),
               R"("inputs":)" + std::string(inputs));
  if (!replace.first.empty()) {
    json.replace(json.find(replace.first), replace.first.size(),
                 replace.second);
  }
  return ::kamerton::contracts::protocol::parse_request(support::bytes(json));
}

[[nodiscard]] ::kamerton::artifacts::ArtifactPayload
payload_of(const ::kamerton::contracts::protocol::RunnerRequest &request) {
  return {request.expected_outputs().front(), support::bytes("{}")};
}

/** A successful result of `request` publishing `declared`'s output. */
[[nodiscard]] runner::ExecutionResult
success_of(const ::kamerton::contracts::protocol::RunnerRequest &request,
           const ::kamerton::contracts::protocol::RunnerRequest &declared) {
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs{
      payload_of(declared)};
  auto report = support::success_report(request, outputs);
  return {0U, std::move(report), std::move(outputs)};
}

[[nodiscard]] runner::ExecutionResult
success_of(const ::kamerton::contracts::protocol::RunnerRequest &request) {
  return success_of(request, request);
}

/** A failed result of `request` with this exit code, status and error. */
[[nodiscard]] runner::ExecutionResult
failed_of(const ::kamerton::contracts::protocol::RunnerRequest &request,
          std::uint8_t exit_code, std::string_view status,
          std::string_view error) {
  auto report = detail::parse_protocol_json(support::success_report(request));
  member(report, "exit_code") = parsed(std::to_string(exit_code));
  member(report, "status") = {.storage = std::string(status)};
  member(report, "error") = parsed(error);
  return {exit_code, detail::canonicalize_protocol_json(report), {}};
}

[[nodiscard]] std::string
outcome(const ::kamerton::contracts::protocol::RunnerRequest &request,
        const runner::ExecutionResult &result) {
  try {
    detail::authenticate_report(request, result);
  } catch (const runner::RunnerError &error) {
    return error.code() == runner::RunnerErrorCode::output_set_mismatch
               ? error.what()
               : "another refusal code";
  }
  return "admitted";
}

struct ReportCase final {
  std::string_view case_id;
  Edit edit;
  std::string_view message;
};

void check_cases(const ::kamerton::contracts::protocol::RunnerRequest &request,
                 const runner::ExecutionResult &base,
                 std::span<const ReportCase> cases) {
  for (const auto &row : cases) {
    CAPTURE(row.case_id);
    const auto refusal = outcome(request, surgery::edited(base, row.edit));
    CAPTURE(refusal);
    native::expect(refusal == row.message, "report refusal differs");
  }
}

struct FieldEditSpec final {
  std::string_view case_id;
  std::string_view field;
  std::string_view value;
};

template <typename MakeEdit>
void append_field_cases(std::vector<ReportCase> &cases, MakeEdit &&make_edit,
                        std::string_view message,
                        std::initializer_list<FieldEditSpec> specs) {
  for (const auto &spec : specs) {
    cases.push_back(
        {spec.case_id,
         make_edit(std::string(spec.field), std::string(spec.value)), message});
  }
}

[[nodiscard]] Edit set(std::string field, std::string value) {
  return [field = std::move(field), value = std::move(value)](
             JsonValue &report) { member(report, field) = parsed(value); };
}

[[nodiscard]] Edit set_provenance(std::string field, std::string value) {
  return
      [field = std::move(field), value = std::move(value)](JsonValue &report) {
        member(member(report, "provenance"), field) = parsed(value);
      };
}

[[nodiscard]] Edit both(Edit first, Edit second) {
  return [first = std::move(first),
          second = std::move(second)](JsonValue &report) {
    first(report);
    second(report);
  };
}

TEST_CASE("Should refuse a report whose exit code or identity differs from its "
          "request and result when given a successful forward result and one "
          "identity defect per case") {
  // Given: a successful forward result and one identity defect per case.
  const auto request = request_of("forward");
  const auto base = success_of(request);
  const std::string closed =
      "report exit_code must be a closed integer exit code";
  const std::string identity =
      "report identity or exit classification does not match its request";
  const Edit other_engine = [](JsonValue &report) {
    member(member(report, "requested_execution"),
           "engine_id") = {.storage = std::string("other")};
  };
  const Edit other_resolved = [](JsonValue &report) {
    member(member(report, "resolved_execution"),
           "engine_id") = {.storage = std::string("other")};
  };
  std::vector<ReportCase> cases{
      {"valid", [](JsonValue &) {}, "admitted"},
      {"requested_execution", other_engine, identity},
      {"resolved_execution", other_resolved, identity},
      {"refusal_on_success", set("refusal", "{}"),
       "report payload does not match its outcome classification"},
  };
  append_field_cases(cases, set, closed,
                     {
                         {"exit_code_text", "exit_code", R"("0")"},
                         {"exit_code_negative", "exit_code", "-1"},
                         {"exit_code_above_byte", "exit_code", "256"},
                         {"exit_code_fraction", "exit_code", "0.5"},
                     });
  const auto sha_zero = std::string(64U, '0');
  const auto bad_digest = "\"" + sha_zero + "\"";
  append_field_cases(
      cases, set, identity,
      {
          {"exit_code_of_another_result", "exit_code", "1"},
          {"contract_id", "contract_id", R"("kamerton:other:1.0")"},
          {"request_id", "request_id", R"("request-2")"},
          {"request_sha256", "request_sha256", bad_digest},
          {"verb", "verb", R"("init")"},
          {"status", "status", R"("failed")"},
      });
  // When: check_cases exercises the stated case inputs.
  // Then: only the unedited report is admitted, each defect is refused
  // with its exact message.
  check_cases(request, base, cases);
}

TEST_CASE("Should refuse report bytes that are not exact RFC 8785 JSON when "
          "given the valid report followed by one space") {
  // Given: the valid report followed by one space.
  const auto request = request_of("forward");
  const auto base = success_of(request);
  auto bytes = std::vector<std::byte>(base.report_bytes().begin(),
                                      base.report_bytes().end());
  bytes.push_back(std::byte{' '});
  const runner::ExecutionResult padded(
      0U, std::move(bytes),
      std::vector<::kamerton::artifacts::ArtifactPayload>(
          base.outputs().begin(), base.outputs().end()));
  // When: outcome exercises the stated case inputs.
  // Then: the reader refuses the non-canonical bytes.
  CHECK(outcome(request, padded) == "report must be exact RFC 8785 JSON bytes");
}

TEST_CASE("Should refuse a report whose inputs, outputs or declarations do not "
          "bind the exact request and published bytes when given requests with "
          "and without one input, and results whose output differs from its "
          "declaration in one identity field") {
  // Given: requests with and without one input, and results whose output
  // differs from its declaration in one identity field.
  const auto request = request_of("forward");
  const auto with_input = request_of("forward", "[" + input_json("x") + "]");
  const auto base = success_of(request);
  const auto input_base = success_of(with_input);
  const std::string report_input = input_json("x");
  const std::array<ReportCase, 3U> cases{{
      {.case_id = "input_not_requested",
       .edit = set("inputs", "[" + report_input + "]"),
       .message = "report input evidence is incomplete"},
      {.case_id = "outputs_omitted",
       .edit = set("outputs", "[]"),
       .message = "report output evidence is incomplete"},
      {.case_id = "output_digest",
       .edit =
           [](JsonValue &report) {
             member(element(member(report, "outputs"), 0U),
                    "sha256") = {.storage = digest('d')};
           },
       .message = "report output evidence does not match its exact bytes"},
  }};
  check_cases(request, base, cases);
  const std::array<ReportCase, 2U> input_cases{{
      {.case_id = "input_bound",
       .edit = set("inputs", "[" + report_input + "]"),
       .message = "admitted"},
      {.case_id = "input_digest",
       .edit = set("inputs", "[" + input_json("y") + "]"),
       .message = "report input evidence does not match its request"},
  }};
  check_cases(with_input, input_base, input_cases);
  // When: a successful result omits its declared output, or publishes an
  // output declared with another name, contract, media type or path.
  const runner::ExecutionResult omitted(0U, support::success_report(request),
                                        {});
  CHECK(outcome(request, omitted) ==
        "successful result does not cover every declared output");
  const std::array<std::pair<std::string_view, std::string_view>, 4U>
      declarations{{
          {R"("name":"result")", R"("name":"other_result")"},
          {"kamerton:test_result:1.0", "kamerton:test_result:2.0"},
          {"application/json", "application/octet-stream"},
          {"outputs/result.json", "outputs/other.json"},
      }};
  for (const auto &replace : declarations) {
    CAPTURE(replace.second);
    const auto declared = request_of("forward", "[]", replace);
    // Then: each is refused as a declaration mismatch.
    CHECK(outcome(request, success_of(request, declared)) ==
          "result output identity does not match its declaration");
  }
}

TEST_CASE("Should refuse a failed report whose error payload is empty or an "
          "unimplemented operation without its reached route when given failed "
          "forward results with each error payload") {
  // Given: failed forward results with each error payload.
  const auto request = request_of("forward");
  const std::string unimplemented =
      "unimplemented operation requires a reached route and failed exit";
  const std::array<std::pair<std::string_view, std::string_view>, 5U> errors{{
      {R"({"message":"m","reason_code":""})", "error text must be nonempty"},
      {R"({"message":"","reason_code":"r"})", "error text must be nonempty"},
      {R"({"message":"m","reached_route":"","reason_code":)"
       R"("operation_not_implemented"})",
       unimplemented},
      {R"({"message":"m","reached_route":"route","reason_code":)"
       R"("operation_not_implemented"})",
       "admitted"},
      {R"({"message":"m","reason_code":"r"})", "admitted"},
  }};
  // When: native::expect exercises the stated case inputs.
  for (const auto &[error, message] : errors) {
    CAPTURE(error);
    native::expect(outcome(request, failed_of(request, 1U, "failed", error)) ==
                       message,
                   "error payload outcome differs");
  }
  // And: an unimplemented operation is refused under any other failure.
  // Then: each exit-1 error meets its exact outcome.
  CHECK(outcome(request,
                failed_of(request, 2U, "usage_or_configuration_error",
                          R"({"message":"m","reached_route":"route",)"
                          R"("reason_code":"operation_not_implemented"})")) ==
        unimplemented);
}

TEST_CASE("Should require state provenance exactly on successful "
          "optimizer-state consumers when given successful results of each "
          "verb class with provenance edits") {
  // Given: successful results of each verb class with provenance edits.
  const std::string state = "state provenance does not match a successful "
                            "optimizer-state consumer";
  const std::string init =
      "init report cannot invent graph snapshots or consumed training state";
  const std::string source = R"(")" + digest('e') + R"(")";
  const auto evidence = set_provenance(
      "update_evidence",
      R"({"after":{},"before":{},"freeze_selection_artifact_identity":null})");
  struct VerbCase final {
    std::string_view verb;
    ReportCase row;
  };
  const std::array<VerbCase, 12U> cases{{
      {"forward",
       {.case_id = "source_not_a_digest",
        .edit = set_provenance("source_state_configuration_sha256", R"("abc")"),
        .message = "source configuration must be null or a canonical digest"}},
      {"forward",
       {.case_id = "source_on_a_non_consumer",
        .edit = set_provenance("source_state_configuration_sha256", source),
        .message = state}},
      {"forward",
       {.case_id = "steps_on_a_non_train_verb",
        .edit = set_provenance("train_steps", "[{}]"),
        .message = "report cannot expose uncommitted or non-train steps"}},
      {"apply-optimizer",
       {.case_id = "update_evidence_missing",
        .edit = [](JsonValue &) {},
        .message = state}},
      {"train-step",
       {.case_id = "update_evidence_missing",
        .edit = [](JsonValue &) {},
        .message = state}},
      {"apply-optimizer",
       {.case_id = "update_evidence_and_source",
        .edit =
            both(evidence,
                 set_provenance("source_state_configuration_sha256", source)),
        .message = "admitted"}},
      {"apply-optimizer",
       {.case_id = "source_missing", .edit = evidence, .message = state}},
      {"reset-neurons",
       {.case_id = "source_missing",
        .edit = [](JsonValue &) {},
        .message = state}},
      {"reset-neurons",
       {.case_id = "source_named",
        .edit = set_provenance("source_state_configuration_sha256", source),
        .message = "admitted"}},
      {"reset-neurons",
       {.case_id = "update_evidence_on_reset",
        .edit =
            both(evidence,
                 set_provenance("source_state_configuration_sha256", source)),
        .message = state}},
      {"init",
       {.case_id = "snapshot_invented",
        .edit = set_provenance("snapshots", "[{}]"),
        .message = init}},
      {"init",
       {.case_id = "selftest_invented",
        .edit = set_provenance("selftest", "{}"),
        .message = init}},
  }};
  // When: request_of exercises the stated case inputs.
  // Then: each verb's report meets its exact outcome.
  for (const auto &[verb, row] : cases) {
    CAPTURE(verb);
    const auto request = request_of(verb);
    check_cases(request, success_of(request), std::span(&row, 1U));
  }
}

/** A one-step train provenance joined to the step input and target. */
[[nodiscard]] JsonValue train_provenance() {
  const auto identity = [](std::string_view name) {
    return R"({"byte_count":"2","contract_id":"kamerton:test_input:1.0",)"
           R"("media_type":"application/json","name":")" +
           std::string(name) + R"(","sha256":")" + digest('c') + R"("})";
  };
  return parsed(
      R"({"selftest":null,"snapshots":[],)"
      R"("source_state_configuration_sha256":null,"train_steps":[)"
      R"({"incoming_parameter_generation_id":")" +
      digest('a') + R"(","input_artifact_identity":)" +
      identity("step_00000000_input") +
      R"(,"loss":0.25,"outgoing_parameter_generation_id":")" + digest('b') +
      R"(","step_ordinal":"00000000","target_artifact_identity":)" +
      identity("step_00000000_target") +
      R"(}],"update_evidence":{"after":{"parameter_generation_id":")" +
      digest('b') +
      R"(","update_count":"1"},"before":{"parameter_generation_id":")" +
      digest('a') +
      R"(",)"
      R"("update_count":"0"},"freeze_selection_artifact_identity":null}})");
}

TEST_CASE("Should refuse train step records and update counts that do not join "
          "the request artifacts and the generation chain when given a train "
          "request with the step input and target, a valid one-step "
          "provenance, and one defect per case") {
  // Given: a train request with the step input and target, a valid one-step
  // provenance, and one defect per case.
  const auto request =
      request_of("train", "[" + input_json("step_00000000_input") + "," +
                              input_json("step_00000000_target") + "]");
  const std::string canonical =
      "update count must be a canonical unsigned decimal";
  const std::string join = "train update evidence does not join its final step";
  const std::string malformed = "train step generation or loss is malformed";
  const std::string bind =
      "train step record does not bind its exact request artifact";
  const auto step = [](std::string field, std::string value) {
    return [field = std::move(field),
            value = std::move(value)](JsonValue &provenance) {
      member(element(member(provenance, "train_steps"), 0U), field) =
          parsed(value);
    };
  };
  const auto count = [](std::string side, std::string value) {
    return [side = std::move(side),
            value = std::move(value)](JsonValue &provenance) {
      member(member(member(provenance, "update_evidence"), side),
             "update_count") = {.storage = std::string(value)};
    };
  };
  const auto input_identity = [](std::string field, std::string value) {
    return [field = std::move(field),
            value = std::move(value)](JsonValue &provenance) {
      member(member(element(member(provenance, "train_steps"), 0U),
                    "input_artifact_identity"),
             field) = {.storage = std::string(value)};
    };
  };
  std::vector<ReportCase> cases{
      {"valid", [](JsonValue &) {}, "admitted"},
      {"no_steps",
       [](JsonValue &provenance) {
         member(provenance, "train_steps") = parsed("[]");
       },
       "a successful train reports one record per executed step"},
      {"count_decreases", count("before", "2"), join},
      {"record_field_missing",
       [](JsonValue &provenance) {
         auto &record = std::get<detail::JsonObject>(
             element(member(provenance, "train_steps"), 0U).storage);
         record.names.pop_back();
         record.values.pop_back();
       },
       "train step has an unknown or missing field"},
      {"before_not_an_object",
       [](JsonValue &provenance) {
         member(member(provenance, "update_evidence"), "before") = parsed("[]");
       },
       "before must be an object"},
      {"identity_not_an_object", step("input_artifact_identity", "[]"),
       "content identity must be an object"},
  };
  append_field_cases(cases, count, canonical,
                     {{"count_not_decimal", "before", "x"},
                      {"count_trailing_text", "before", "1x"},
                      {"count_leading_zero", "before", "00"}});
  append_field_cases(cases, step, malformed,
                     {{"loss_as_text", "loss", R"("0.25")"},
                      {"outgoing_not_a_digest",
                       "outgoing_parameter_generation_id", R"("g1")"}});
  const auto bad_digest = digest('f');
  append_field_cases(
      cases, input_identity, bind,
      {{"identity_name", "name", "step_00000000_target"},
       {"identity_contract", "contract_id", "kamerton:other_input:1.0"},
       {"identity_media_type", "media_type", "text/plain"},
       {"identity_byte_count", "byte_count", "3"},
       {"identity_digest", "sha256", bad_digest}});
  // When: train_provenance exercises the stated case inputs.
  for (const auto &row : cases) {
    CAPTURE(row.case_id);
    auto provenance = train_provenance();
    row.edit(provenance);
    std::string refusal = "admitted";
    try {
      detail::validate_train_provenance(
          std::get<detail::JsonObject>(provenance.storage), request);
    } catch (const runner::RunnerError &error) {
      refusal = error.code() == runner::RunnerErrorCode::output_set_mismatch
                    ? error.what()
                    : "another refusal code";
    }
    CAPTURE(refusal);
    native::expect(refusal == row.message, "train provenance refusal differs");
  }
  // And: a request without the step artifacts cannot bind the record.
  auto provenance = train_provenance();
  std::string refusal = "admitted";
  try {
    detail::validate_train_provenance(
        std::get<detail::JsonObject>(provenance.storage), request_of("train"));
  } catch (const runner::RunnerError &error) {
    refusal = error.what();
  }
  // Then: each edited provenance meets its exact outcome.
  CHECK(refusal == bind);
}

} // namespace
