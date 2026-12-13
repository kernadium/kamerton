// source-exception: rules=SOURCE_MODULE_SIZE; reason=One shared protocol command fixture covers request admission selftest provenance and role contracts together; owner=CPP
#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "current_configuration_test_support.hpp"
#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/artifacts/publication.hpp"
#include "kamerton/contracts/protocol/error.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/runner/protocol_command.hpp"
#include "kamerton/runner/selftest.hpp"

namespace {
namespace artifacts = kamerton::artifacts;
namespace configuration = kamerton::configuration;
namespace protocol = kamerton::contracts::protocol;
namespace wire = kamerton::contracts::protocol::detail;
namespace runner = kamerton::runner;

constexpr std::string_view sample_sha256 =
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

constexpr runner::TrainStepRoleMessages custom_step_messages{
    "custom invalid digits message", "custom invalid suffix message",
    "custom empty steps message",    "custom incomplete pair message",
    "custom noncontiguous message",
};

int doubled(int value) { return 2 * value; }

template <std::size_t Count>
[[nodiscard]] std::array<char *, Count>
cli_pointers(std::array<std::string, Count> &tokens) {
  std::array<char *, Count> pointers{};
  for (std::size_t index = 0U; index < Count; ++index) {
    pointers.at(index) = tokens.at(index).data();
  }
  return pointers;
}

template <std::size_t Count>
[[nodiscard]] std::optional<runner::ParsedProcessArguments>
parse_cli(std::array<std::string, Count> &tokens) {
  auto pointers = cli_pointers(tokens);
  return runner::parse_process_arguments(static_cast<int>(Count),
                                         pointers.data());
}

template <std::size_t Count, typename Callback>
[[nodiscard]] int run_cli(std::array<std::string, Count> tokens,
                          Callback &&callback) {
  auto pointers = cli_pointers(tokens);
  return runner::run_main_process(static_cast<int>(Count), pointers.data(),
                                  std::forward<Callback>(callback));
}

[[nodiscard]] artifacts::ArtifactPayload
make_json_payload(std::string_view role, std::string_view contract_id,
                  std::string_view path, std::string_view json) {
  return artifacts::ArtifactPayload(
      protocol::OutputDeclaration(std::string(role), std::string(contract_id),
                                  "application/json", std::string(path)),
      kamerton::test::bytes_of(json));
}

[[nodiscard]] artifacts::ArtifactPayload
make_producer_payload(std::string_view json) {
  return make_json_payload("parameter_state_report",
                           "kamerton:engine_protocol:1.0", "out/report.json",
                           json);
}

[[nodiscard]] artifacts::ArtifactPayload make_reset_event_payload() {
  return make_json_payload("last_reset_event", "kamerton:engine_protocol:1.0",
                           "out/reset.json", R"({"epoch":"1"})");
}

std::vector<std::string> observed_allowed_verbs;

[[nodiscard]] wire::JsonValue
parse_producer_report(const artifacts::ArtifactPayload &payload,
                      std::span<const std::string_view> allowed_verbs) {
  observed_allowed_verbs.assign(allowed_verbs.begin(), allowed_verbs.end());
  wire::JsonValue document = wire::parse_protocol_json(payload.bytes());
  const auto &object = wire::require_object(document, "parameter producer");
  const std::string &verb =
      wire::require_string(wire::required(object, "verb", "report"), "verb");
  if (!std::ranges::contains(allowed_verbs, std::string_view(verb))) {
    throw protocol::ProtocolError(
        protocol::ProtocolErrorCode::invalid_request_schema,
        "unexpected producer verb");
  }
  return document;
}

[[noreturn]] void throw_identity_refusal(std::string_view message) {
  throw runner::RunnerError(runner::RunnerErrorCode::substitution_not_allowed,
                            message);
}

void ignore_identity_refusal(std::string_view) {}
[[nodiscard]] std::optional<runner::AdmittedParameterProducer>
admit_producer(std::span<const artifacts::ArtifactPayload> inputs,
               bool consumes_training_state) {
  return runner::admit_parameter_producer_inputs(
      inputs, consumes_training_state, parse_producer_report,
      throw_identity_refusal);
}

[[nodiscard]] protocol::RunnerRequest
make_request_envelope(std::string_view verb, std::string_view inputs_json) {
  const std::string text =
      R"({"allow_substitution":false,"configuration":{},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[],"inputs":)" +
      std::string(inputs_json) +
      R"(,"output_directory":"outputs","request_id":"unit_request","requested_execution":{"accumulation_dtype":"fp32","backend_id":"none","compute_dtype":"fp32","configuration_id":"none","device_id":"none","engine_id":"none","master_dtype":"fp32","materialization_permission":"none","provider_id":"none","storage_dtype":"fp32","target_id":"none"},"verb":")" +
      std::string(verb) + R"("})";
  return protocol::parse_request(configuration::test_support::bytes(text));
}

[[nodiscard]] protocol::RunnerRequest
make_train_request(std::span<const std::string_view> role_names) {
  std::string inputs_json = "[";
  for (std::size_t index = 0U; index < role_names.size(); ++index) {
    if (index > 0U) {
      inputs_json.push_back(',');
    }
    const std::string role(role_names[index]);
    inputs_json +=
        R"({"byte_count":"4","contract_id":"kamerton:tensorpack:1.0","media_type":"application/vnd.kamerton.tensorpack+binary","name":")" +
        role + R"(","path":"in/)" + role + R"(.tpk","sha256":")" +
        std::string(sample_sha256) + R"("})";
  }
  inputs_json.push_back(']');
  return make_request_envelope("train", inputs_json);
}

std::size_t validated_step_inputs = 0U;
void record_step_input(const protocol::ArtifactReference &) {
  ++validated_step_inputs;
}

using ContractGroup = std::pair<std::optional<std::string_view>,
                                std::span<const std::string_view>>;

template <typename ResolveContract>
void verify_contract_groups(std::span<const ContractGroup> groups,
                            ResolveContract &&resolve) {
  for (const auto &[expected, roles] : groups) {
    for (const std::string_view role : roles) {
      CAPTURE(role);
      CHECK(resolve(role) == expected);
    }
  }
}

} // namespace

TEST_CASE("Should name each command verb when mapping the verb back") {
  // Given: every PROTOCOL-001 ordinary command in enumerator order.
  constexpr auto last =
      static_cast<std::uint8_t>(runner::ProtocolCommand::selftest);
  for (std::uint8_t value = 0U; value <= last; ++value) {
    const auto command = static_cast<runner::ProtocolCommand>(value);
    // When: the family names the command's verb and maps that verb back.
    const auto verb = runner::protocol_verb(command);
    // Then: the verb names exactly this command.
    CHECK(runner::find_protocol_command(verb) == command);
  }
}

TEST_CASE("Should find no command when a verb is outside the twelve") {
  // Given: an unsupported benchmark verb spelling.
  constexpr std::string_view unsupported = "benchmark";
  // When: the family table looks the verb up.
  const auto command = runner::find_protocol_command(unsupported);
  // Then: no command is named.
  CHECK_FALSE(command.has_value());
}

TEST_CASE("Should run the engine route when dispatching its command") {
  // Given: an engine table that routes only train.
  runner::ProtocolCommandRoutes<int(int)> routes{};
  routes.train = doubled;
  // When: the family dispatches train with the engine's argument.
  const int result = runner::route_protocol_command(
      runner::ProtocolCommand::train, routes, 21);
  // Then: the engine route ran with that argument.
  CHECK(result == 42);
}

TEST_CASE("Should refuse a command when the table has no route for it") {
  // Given: an engine table that routes only train.
  runner::ProtocolCommandRoutes<int(int)> routes{};
  routes.train = doubled;
  // When: the family prepares to dispatch unrouted forward.
  const auto unrouted = runner::ProtocolCommand::forward;
  // Then: the closed-registry refusal is raised as the family runner error.
  CHECK_THROWS_AS(
      static_cast<void>(runner::route_protocol_command(unrouted, routes, 21)),
      runner::RunnerError);
}

TEST_CASE("Should parse ordinary CLI flags when request and report exist") {
  // Given: a six-token ordinary CLI vector.
  std::array<std::string, 6U> tokens{"engine",    "forward",  "--request",
                                     "request.j", "--report", "report.j"};
  // When: parse_process_arguments parses the CLI vector.
  const auto parsed = parse_cli(tokens);
  // Then: the executable and ordinary process argument grammar are preserved.
  REQUIRE(parsed.has_value());
  CHECK(parsed->executable == "engine");
  CHECK(runner::is_ordinary_process_arguments(parsed->arguments));
}

TEST_CASE("Should parse session CLI flags when session and report exist") {
  // Given: a five-token session CLI vector.
  std::array<std::string, 5U> tokens{"engine", "train", "--session", "--report",
                                     "report.j"};
  // When: parse_process_arguments parses the session CLI vector.
  const auto parsed = parse_cli(tokens);
  // Then: the parsed arguments retain --session and are not ordinary arguments.
  REQUIRE(parsed.has_value());
  CHECK(parsed->arguments.at(1U) == "--session");
  CHECK_FALSE(runner::is_ordinary_process_arguments(parsed->arguments));
}

TEST_CASE("Should return exit two when CLI uses an abbreviated prefix") {
  // Given: a CLI vector with the abbreviated prefix --sess.
  const std::array<std::string, 5U> tokens{"engine", "train", "--sess",
                                           "--report", "report.j"};
  // When: run_main_process evaluates the abbreviated flag.
  const int exit_code =
      run_cli(tokens, [](std::string_view, auto) { return 0; });
  // Then: getopt prefix broadening is refused with usage exit 2.
  CHECK(exit_code == 2);
}

TEST_CASE("Should return exit four when pre-admission throws an exception") {
  // Given: a valid session CLI vector whose process callback throws.
  const std::array<std::string, 5U> tokens{"engine", "train", "--session",
                                           "--report", "report.j"};
  // When: run_main_process invokes the throwing callback.
  const int exit_code = run_cli(tokens, [](std::string_view, auto) -> int {
    throw std::runtime_error("pre-admission failure");
  });
  // Then: the unauthenticated failure maps to PROTOCOL-001 exit 4.
  CHECK(exit_code == 4);
}

TEST_CASE("Should refuse session arguments when opening ordinary request") {
  // Given: session-shaped process arguments instead of --request/--report.
  constexpr std::array<std::string_view, 4U> session_arguments{
      "train", "--session", "--report", "report.json"};
  // When: open_ordinary_process_request checks its argument precondition.
  constexpr std::uint64_t maximum_bytes = 4096U;
  // Then: RunnerError invalid_request_schema is thrown before file access.
  CHECK_THROWS_WITH_AS(static_cast<void>(runner::open_ordinary_process_request(
                           session_arguments, maximum_bytes)),
                       "ordinary process requires --request and --report paths",
                       runner::RunnerError);
}

TEST_CASE("Should accept valid strings when checking batch item identifiers") {
  // Given: a 128-character identifier using letters, digits, and separators.
  const std::string identifier =
      "Batch_Item.01:alpha-" + std::string(108U, 'x');
  // When: is_canonical_batch_item_id validates the identifier.
  const bool valid = runner::is_canonical_batch_item_id(identifier);
  // Then: the identifier is accepted.
  CHECK(valid);
}

TEST_CASE("Should reject invalid strings when checking batch item "
          "identifiers") {
  // Given: empty, slash-containing, and 129-character batch item identifiers.
  const std::string overlong(129U, 'a');
  const std::array<std::pair<std::string_view, std::string_view>, 3U> scenarios{
      {{"empty_identifier", ""},
       {"slash_character", "batch/item"},
       {"overlong_129_characters", overlong}}};
  for (const auto &[case_id, candidate] : scenarios) {
    CAPTURE(case_id);
    // When: is_canonical_batch_item_id validates the candidate string.
    const bool valid = runner::is_canonical_batch_item_id(candidate);
    // Then: every malformed candidate is rejected.
    CHECK_FALSE(valid);
  }
}

TEST_CASE("Should return nullopt when neither producer input is present") {
  // Given: an input payload span with no authority reports.
  const std::array<artifacts::ArtifactPayload, 1U> plain_inputs{
      make_json_payload("initialization_record", "kamerton:initialization:1.0",
                        "in/init.json", "{}")};
  // When: admit_parameter_producer_inputs inspects the inputs.
  const auto admitted = admit_producer(plain_inputs, true);
  // Then: nullopt is returned so initial-state admission runs instead.
  CHECK_FALSE(admitted.has_value());
}

TEST_CASE("Should admit plain producer when no reset event is present") {
  // Given: a parameter_state_report naming apply-optimizer without reset event.
  observed_allowed_verbs.clear();
  const std::array<artifacts::ArtifactPayload, 1U> producer_inputs{
      make_producer_payload(
          R"({"generation_id":"gen-1","verb":"apply-optimizer"})")};
  // When: admit_parameter_producer_inputs admits the single producer report.
  const auto admitted = admit_producer(producer_inputs, false);
  // Then: reset_payload is null, reset_producer is false, and the four-verb
  // allowlist was passed to read_report.
  REQUIRE(admitted.has_value());
  CHECK_FALSE(admitted->reset_producer);
  CHECK(admitted->reset_payload == nullptr);
  const std::vector<std::string> expected_verbs{"apply-optimizer", "train-step",
                                                "train", "reset-neurons"};
  CHECK(observed_allowed_verbs == expected_verbs);
}

TEST_CASE("Should keep report and reset payload when training continues") {
  // Given: a train-step parameter_state_report accompanied by last_reset_event.
  const std::array<artifacts::ArtifactPayload, 2U> continuation_inputs{
      make_producer_payload(R"({"generation_id":"gen-2","verb":"train-step"})"),
      make_reset_event_payload()};
  // When: admit_parameter_producer_inputs admits the training continuation.
  const auto continuation = admit_producer(continuation_inputs, true);
  // Then: document stays live, reset_producer is false, and reset_payload
  // binds.
  REQUIRE(continuation.has_value());
  CHECK_FALSE(continuation->reset_producer);
  CHECK(continuation->reset_payload == &continuation_inputs.at(1U));
  const auto &report =
      wire::require_object(continuation->document, "parameter producer");
  CHECK(wire::require_string(wire::required(report, "generation_id", "report"),
                             "generation_id") == "gen-2");
}

TEST_CASE("Should mark reset_producer true when reset report has event") {
  // Given: a reset-neurons parameter_state_report and its last_reset_event.
  const std::array<artifacts::ArtifactPayload, 2U> reset_inputs{
      make_producer_payload(
          R"({"generation_id":"gen-3","verb":"reset-neurons"})"),
      make_reset_event_payload()};
  // When: admit_parameter_producer_inputs admits the post-reset graph inputs.
  const auto reset = admit_producer(reset_inputs, false);
  // Then: reset_producer is true and reset_payload points to last_reset_event.
  REQUIRE(reset.has_value());
  CHECK(reset->reset_producer);
  CHECK(reset->reset_payload == &reset_inputs.at(1U));
}

TEST_CASE("Should refuse mismatched reset presence when admitting producer") {
  // Given: missing-reset, unexpected-reset, and orphan-reset input payloads.
  const std::array<artifacts::ArtifactPayload, 1U> missing_reset{
      make_producer_payload(R"({"verb":"reset-neurons"})")};
  const std::array<artifacts::ArtifactPayload, 2U> unexpected_reset{
      make_producer_payload(R"({"verb":"train-step"})"),
      make_reset_event_payload()};
  const std::array<artifacts::ArtifactPayload, 1U> orphan_reset{
      make_reset_event_payload()};
  const std::array<
      std::tuple<std::string_view, std::span<const artifacts::ArtifactPayload>,
                 bool, const char *>,
      3U>
      scenarios{{
          {"reset_without_event", missing_reset, true,
           "reset event presence differs from the named producer"},
          {"unexpected_reset_event", unexpected_reset, false,
           "reset event presence differs from the named producer"},
          {"orphan_reset_event", orphan_reset, true,
           "a reset event cannot replace its producer report"},
      }};
  for (const auto &[case_id, inputs, consumes, message] : scenarios) {
    CAPTURE(case_id);
    // When: admit_parameter_producer_inputs evaluates the invalid input set.
    const bool state_consumer = consumes;
    // Then: the exact refusal message is thrown via the identity callback.
    CHECK_THROWS_WITH_AS(
        static_cast<void>(admit_producer(inputs, state_consumer)), message,
        runner::RunnerError);
  }
}

TEST_CASE("Should fail closed when the identity refusal callback returns") {
  // Given: an orphan last_reset_event and a non-throwing refusal callback.
  const std::array<artifacts::ArtifactPayload, 1U> orphan_reset_inputs{
      make_reset_event_payload()};
  // When: admit_parameter_producer_inputs invokes the returning callback.
  std::optional<runner::RunnerErrorCode> observed_code;
  try {
    static_cast<void>(runner::admit_parameter_producer_inputs(
        orphan_reset_inputs, true, parse_producer_report,
        ignore_identity_refusal));
  } catch (const runner::RunnerError &error) {
    observed_code = error.code();
  }
  // Then: shared admission fails closed with RunnerErrorCode::invalid_artifact.
  CHECK(observed_code ==
        std::optional{runner::RunnerErrorCode::invalid_artifact});
}

TEST_CASE("Should propagate ProtocolError when report reader rejects verb") {
  // Given: a parameter_state_report naming a disallowed forward verb.
  const std::array<artifacts::ArtifactPayload, 1U> disallowed_verb_inputs{
      make_producer_payload(R"({"verb":"forward"})")};
  // When: admit_parameter_producer_inputs delegates to parse_producer_report.
  constexpr bool consumes_state = true;
  // Then: the reader's ProtocolError propagates unconverted.
  CHECK_THROWS_AS(
      static_cast<void>(admit_producer(disallowed_verb_inputs, consumes_state)),
      protocol::ProtocolError);
}

TEST_CASE("Should return nullopt when inspecting a non-step role name") {
  // Given: the shared parameters role name.
  constexpr std::string_view shared_role = "parameters";
  // When: train_step_source_role classifies the role.
  const auto source =
      runner::train_step_source_role(shared_role, custom_step_messages);
  // Then: nullopt is returned without throwing.
  CHECK_FALSE(source.has_value());
}

TEST_CASE("Should return source suffix when inspecting valid step roles") {
  // Given: canonical eight-digit step input and target role names.
  constexpr std::string_view input_role = "step_00000012_input";
  constexpr std::string_view target_role = "step_00000012_target";
  // When: train_step_source_role classifies each role.
  const auto input_source =
      runner::train_step_source_role(input_role, custom_step_messages);
  const auto target_source =
      runner::train_step_source_role(target_role, custom_step_messages);
  // Then: the exact source suffixes are returned.
  CHECK(input_source == std::optional<std::string_view>{"input"});
  CHECK(target_source == std::optional<std::string_view>{"target"});
}

TEST_CASE("Should refuse malformed step tokens when parsing a step role") {
  // Given: step_ role names with malformed digits and an unknown suffix.
  constexpr std::array<std::array<const char *, 3U>, 2U> scenarios{{
      {"fewer_than_eight_digits", "step_0001_input",
       "custom invalid digits message"},
      {"unsupported_role_suffix", "step_00000000_mask",
       "custom invalid suffix message"},
  }};
  for (const auto &[case_id, role, message] : scenarios) {
    CAPTURE(case_id);
    // When: train_step_source_role parses the malformed step token.
    const std::string_view candidate = role;
    // Then: RunnerError carries the caller's exact diagnostic message.
    CHECK_THROWS_WITH_AS(static_cast<void>(runner::train_step_source_role(
                             candidate, custom_step_messages)),
                         message, runner::RunnerError);
  }
}

TEST_CASE("Should sort step pairs and validate inputs when ordering steps") {
  // Given: a train request with step 1 declared before step 0 plus parameters.
  validated_step_inputs = 0U;
  constexpr std::array<std::string_view, 5U> roles{
      "step_00000001_target", "parameters", "step_00000000_target",
      "step_00000001_input", "step_00000000_input"};
  const auto request = make_train_request(roles);
  // When: parse_ordered_train_steps orders and validates the step inputs.
  const auto steps = runner::parse_ordered_train_steps(
      request, custom_step_messages, record_step_input);
  // Then: two contiguous steps are returned and four step inputs validated.
  REQUIRE(steps.size() == 2U);
  CHECK(validated_step_inputs == 4U);
  CHECK(steps.at(0U).ordinal == "00000000");
  CHECK(steps.at(0U).input_role == "step_00000000_input");
  CHECK(steps.at(0U).target_role == "step_00000000_target");
  CHECK(steps.at(1U).ordinal == "00000001");
}

TEST_CASE("Should refuse invalid step sequences when ordering train steps") {
  // Given: empty-step, missing-partner, and non-zero-based train requests.
  constexpr std::array<std::string_view, 1U> no_steps{"parameters"};
  constexpr std::array<std::string_view, 1U> lone_input{"step_00000000_input"};
  constexpr std::array<std::string_view, 2U> skipped_zero{
      "step_00000001_input", "step_00000001_target"};
  const std::array<std::tuple<std::string_view,
                              std::span<const std::string_view>, const char *>,
                   3U>
      scenarios{{
          {"empty_step_sequence", no_steps, "custom empty steps message"},
          {"incomplete_step_pair", lone_input,
           "custom incomplete pair message"},
          {"noncontiguous_from_zero", skipped_zero,
           "custom noncontiguous message"},
      }};
  for (const auto &[case_id, roles, message] : scenarios) {
    CAPTURE(case_id);
    // When: parse_ordered_train_steps validates the step role sequence.
    const auto request = make_train_request(roles);
    // Then: RunnerError carries the caller's exact diagnostic message.
    CHECK_THROWS_WITH_AS(static_cast<void>(runner::parse_ordered_train_steps(
                             request, custom_step_messages)),
                         message, runner::RunnerError);
  }
}

TEST_CASE("Should return nullopt when a closed private selftest passes") {
  // Given: a closed selftest request and non-null selftest provenance object.
  const auto request = make_request_envelope("selftest", "[]");
  const wire::JsonValue selftest{.storage = wire::JsonObject{}};
  // When: validate_completed_private_selftest evaluates a passing run.
  const auto failure =
      runner::validate_completed_private_selftest(request, selftest, true);
  // Then: no protocol failure is returned.
  CHECK_FALSE(failure.has_value());
}

TEST_CASE("Should return selftest_failed when private selftest fails") {
  // Given: a closed selftest request and non-null selftest provenance object.
  const auto request = make_request_envelope("selftest", "[]");
  const wire::JsonValue selftest{.storage = wire::JsonObject{}};
  // When: validate_completed_private_selftest evaluates a failing run.
  const auto failure =
      runner::validate_completed_private_selftest(request, selftest, false);
  // Then: exit code 1 with selftest_failed reason_code is returned.
  REQUIRE(failure.has_value());
  CHECK(failure->exit_code == 1U);
  CHECK(failure->reason_code == "selftest_failed");
}

TEST_CASE("Should refuse private selftest when provenance is null") {
  // Given: a closed selftest request paired with a null selftest JSON value.
  const auto request = make_request_envelope("selftest", "[]");
  // When: validate_completed_private_selftest checks null provenance.
  const wire::JsonValue null_selftest{.storage = nullptr};
  // Then: RunnerError invalid_operation_shape refuses completion.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(runner::validate_completed_private_selftest(
          request, null_selftest, true)),
      "completed private selftest requires its closed request",
      runner::RunnerError);
}

TEST_CASE("Should resolve source tensor shapes when loss identity varies") {
  // Given: a model with input_width 16 and output_width 8 across MSE and
  // softmax_cross_entropy workloads of batch_size 4.
  using configuration::LossIdentity::mean_squared_error;
  using configuration::LossIdentity::softmax_cross_entropy;
  const configuration::ModelConfiguration model(16, 24, 32, 1, 8, false, 1e-6);
  const std::array<std::tuple<std::string_view, configuration::LossIdentity,
                              std::string_view, std::vector<std::uint64_t>>,
                   3U>
      scenarios{{
          {"mse_input_shape", mean_squared_error, "input", {4U, 16U}},
          {"mse_target_shape", mean_squared_error, "target", {4U, 8U}},
          {"softmax_target_shape", softmax_cross_entropy, "target", {4U}},
      }};
  for (const auto &[case_id, loss, role, expected] : scenarios) {
    CAPTURE(case_id);
    const configuration::WorkloadConfiguration workload(4, loss);
    // When: graph_source_tensor_shape resolves the role's expected dimensions.
    const auto shape =
        artifacts::graph_source_tensor_shape(workload, model, role);
    // Then: the tensor shape matches the configured batch and width law.
    CHECK(std::ranges::equal(shape.dimensions(), expected));
  }
}

TEST_CASE("Should map shared training input roles when roles match") {
  // Given: all eight shared training input roles grouped by contract plus
  // input.
  constexpr std::array<std::string_view, 2U> tensor_pack_roles{
      "parameters", "optimizer_state_tensorpack"};
  constexpr std::array<std::string_view, 2U> state_roles{"optimizer_state",
                                                         "neuron_reset_ledger"};
  constexpr std::array<std::string_view, 1U> initialization_roles{
      "initialization_record"};
  constexpr std::array<std::string_view, 3U> protocol_roles{
      "reset_selection", "parameter_state_report", "last_reset_event"};
  constexpr std::array<std::string_view, 1U> unknown_roles{"input"};
  const std::array<ContractGroup, 5U> groups{{
      {runner::tensor_pack_contract_id, tensor_pack_roles},
      {runner::optimizer_state_contract_id, state_roles},
      {protocol::initialization_record_contract_id, initialization_roles},
      {protocol::engine_protocol_contract_id, protocol_roles},
      {std::nullopt, unknown_roles},
  }};
  // When: shared_training_input_contract classifies each role name.
  const auto resolve = [](std::string_view role) {
    return runner::shared_training_input_contract(role, "reset_selection");
  };
  // Then: shared roles map to their contracts and others return nullopt.
  verify_contract_groups(groups, resolve);
}

TEST_CASE("Should map final-state output roles when roles match") {
  // Given: all four final-state output roles grouped by contract plus output.
  constexpr std::array<std::string_view, 2U> tensor_pack_roles{
      "next_parameters", "next_optimizer_state_tensorpack"};
  constexpr std::array<std::string_view, 2U> state_roles{
      "next_optimizer_state", "next_neuron_reset_ledger"};
  constexpr std::array<std::string_view, 1U> unknown_roles{"output"};
  const std::array<ContractGroup, 3U> groups{{
      {runner::tensor_pack_contract_id, tensor_pack_roles},
      {runner::optimizer_state_contract_id, state_roles},
      {std::nullopt, unknown_roles},
  }};
  // When: next_state_output_contract classifies each output role name.
  const auto resolve = runner::next_state_output_contract;
  // Then: final-state roles map to their contracts and others return nullopt.
  verify_contract_groups(groups, resolve);
}
