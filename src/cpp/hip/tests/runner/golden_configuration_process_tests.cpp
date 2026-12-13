#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "../../../test/current_golden_test_support.hpp"
#include "../../../test/test_assertion_support.hpp"
#include "../engine/engine_test_support.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "process_test_support.hpp"

// The four v1 golden training configurations go through the real executable
// with their model and optimizer bytes exactly as the goldens write them. Only
// the execution section is bound to this engine's GPU BF16 route and the
// workload is nulled, as NAMESPACE-001 init requires. The current suite
// supplies each golden object reference at runtime.

namespace {
namespace native = kamerton::hip::engine::test_support;
namespace process = kamerton::hip::runner::process_test_support;

/** One golden training case and its golden initialization lineage. */
struct GoldenCase final {
  std::string name;
  std::string configuration;
  std::string parameters;
  std::string record;
  std::string state;
  std::string ledger;
  std::string model;
  /** The adversarial case's initial parameters are an authored hostile fixture,
   * not the seeded initialization, so only its state and model identity are
   * golden for init. */
  bool seeded_parameters;
};

GoldenCase golden_case(std::string_view roster) {
  namespace fixture = kamerton::current_golden_test_support;
  namespace wire = kamerton::contracts::protocol::detail;
  const std::filesystem::path repository{KAMERTON_RUNNER_REPOSITORY};
  const auto manifest = fixture::case_manifest(repository, roster, "fp32");
  const auto record =
      fixture::case_artifact(repository, manifest, "initialization_record");
  const auto record_document = wire::parse_protocol_json(record.bytes());
  const auto manifest_document = wire::parse_protocol_json(manifest.bytes());
  const auto digest = [&](std::string_view role) {
    return fixture::case_artifact(repository, manifest, role)
        .reference()
        .sha256();
  };
  return {.name = kamerton::common_selftest_test_support::text(
              wire::require_object(manifest_document, "case"), "variant_id"),
          .configuration = digest("configuration"),
          .parameters = digest("initial_parameters"),
          .record = record.reference().sha256(),
          .state = digest("initial_optimizer_state_tensorpack"),
          .ledger = digest("initial_neuron_reset_ledger"),
          .model = kamerton::common_selftest_test_support::text(
              wire::require_object(record_document, "initialization"),
              "model_sha256"),
          .seeded_parameters = roster != "1-adv"};
}

std::array<GoldenCase, 4U> golden_cases() {
  return {golden_case("1-adv"), golden_case("2a"), golden_case("2b"),
          golden_case("3")};
}

constexpr std::string_view device_execution =
    R"({"accumulation_dtype":"fp32","backend_id":"rocm_hip","compute_dtype":"bf16","configuration_id":"cpp_hip_rocm_gfx1151_bf16","device_id":"gfx1151","engine_id":"cpp_hip","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"hipblaslt","storage_dtype":"bf16","target_id":"gpu"})";
constexpr std::string_view seed = R"({"parameter_seed":"0x0000000000000123"})";
constexpr std::string_view tensorpack_kind =
    R"("contract_id":"kamerton:tensorpack:1.0","media_type":"application/vnd.kamerton.tensorpack.v1")";
constexpr std::string_view state_kind =
    R"("contract_id":"kamerton:optimizer_state:1.0","media_type":"application/json")";
constexpr std::string_view record_kind =
    R"("contract_id":"kamerton:initialization:1.0","media_type":"application/json")";

[[nodiscard]] std::string golden_path(std::string_view digest) {
  return "objects/sha256/" + std::string(digest.substr(0U, 2U)) + "/" +
         std::string(digest);
}

using kamerton::test::bytes_of;
using kamerton::test::text_of;

[[nodiscard]] std::string digest_of(const std::filesystem::path &path) {
  return kamerton::cryptography::sha256_hex(native::read_bytes(path.string()));
}

/** One object member of a configuration and the value that replaces it. */
struct MemberReplacement final {
  std::string_view key;
  std::string_view replacement;
};

/** Replaces the object value of member `key` (braces matched; configuration
 * strings contain no braces) with `replacement`. */
void replace_object_member(std::string &document,
                           const MemberReplacement &member_replacement) {
  const std::string_view key = member_replacement.key;
  const std::string_view replacement = member_replacement.replacement;
  const std::string member = "\"" + std::string(key) + "\":";
  const std::size_t start = document.find(member);
  native::expect(start != std::string::npos &&
                     start + member.size() < document.size() &&
                     document[start + member.size()] == '{',
                 "configuration member is not an object");
  std::size_t depth = 0U;
  std::size_t end = start + member.size();
  for (; end < document.size(); ++end) {
    if (document[end] == '{') {
      ++depth;
    } else if (document[end] == '}' && --depth == 0U) {
      break;
    }
  }
  native::expect(end < document.size(), "configuration member is unterminated");
  document.replace(start, end + 1U - start, member + std::string(replacement));
}

[[nodiscard]] std::string bound_to_init(std::string configuration) {
  replace_object_member(configuration, {.key = "execution_configuration",
                                        .replacement = device_execution});
  replace_object_member(
      configuration, {.key = "workload_configuration", .replacement = "null"});
  return configuration;
}

[[nodiscard]] std::string output(std::string_view role, std::string_view kind,
                                 std::string_view path) {
  return "{" + std::string(kind) + ",\"name\":\"" + std::string(role) +
         "\",\"path\":\"" + std::string(path) + "\"}";
}

/** Writes seed.json and an init request whose TensorPack outputs land at their
 * golden object paths, as the initialization record binds output paths. */
void write_init_request(const std::filesystem::path &directory,
                        std::string_view configuration,
                        const GoldenCase &golden, bool training) {
  process::write_fixture(directory / "seed.json", bytes_of(seed));
  std::string outputs =
      output("initial_parameters", tensorpack_kind,
             golden_path(golden.parameters)) +
      "," + output("initialization_record", record_kind, "objects/record.json");
  std::filesystem::create_directories(
      (directory / golden_path(golden.parameters)).parent_path());
  if (training) {
    std::filesystem::create_directories(
        (directory / golden_path(golden.state)).parent_path());
    outputs += "," +
               output("initial_optimizer_state_tensorpack", tensorpack_kind,
                      golden_path(golden.state)) +
               "," +
               output("initial_neuron_reset_ledger", state_kind,
                      "objects/ledger.json") +
               "," +
               output("initial_optimizer_state", state_kind,
                      "objects/descriptor.json");
  }
  const std::string request =
      R"({"allow_substitution":false,"configuration":)" +
      std::string(configuration) +
      R"(,"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[)" +
      outputs + R"(],"inputs":[{"byte_count":")" + std::to_string(seed.size()) +
      R"(","contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"initialization_input","path":"seed.json","sha256":")" +
      kamerton::cryptography::sha256_hex(bytes_of(seed)) +
      R"("}],"output_directory":"objects","request_id":"golden-init","requested_execution":)" +
      std::string(device_execution) + R"(,"verb":"init"})";
  process::write_fixture(directory / "request.json", bytes_of(request));
}

[[nodiscard]] std::string golden_configuration(const GoldenCase &golden) {
  namespace support = kamerton::common_selftest_test_support;
  const auto bytes = native::read_bytes(
      (support::golden_directory(
           KAMERTON_RUNNER_REPOSITORY,
           support::inventory_bytes(KAMERTON_RUNNER_REPOSITORY)) /
       golden_path(golden.configuration))
          .string());
  native::expect(kamerton::cryptography::sha256_hex(bytes) ==
                     golden.configuration,
                 "golden configuration identity differs");
  return text_of(bytes);
}

TEST_CASE("Should reproduce the golden initialization lineage when a golden "
          "training configuration initializes") {
  for (const auto &golden : golden_cases()) {
    CAPTURE(golden.name);
    // Given: the exact golden configuration bound to this engine's GPU BF16
    // route.
    const auto directory = process::case_directory("golden-init");
    std::filesystem::create_directories(directory / "objects");
    write_init_request(directory, bound_to_init(golden_configuration(golden)),
                       golden, true);
    // When: the black-box executable runs init as the protocol harness does.
    const int exit_code =
        process::run_executable(directory, "init", {}, "objects/report.json");
    // Then: the golden configuration is admitted and the golden lineage
    // results.
    native::expect(exit_code == 0, "golden training configuration refused");
    native::expect(digest_of(directory / golden_path(golden.state)) ==
                       golden.state,
                   "initial optimizer state differs from the golden");
    const auto record = text_of(
        native::read_bytes((directory / "objects/record.json").string()));
    native::expect(record.contains("\"model_sha256\":\"" +
                                   std::string(golden.model) + "\""),
                   "initialization record binds another model identity");
    if (golden.seeded_parameters) {
      native::expect(digest_of(directory / golden_path(golden.parameters)) ==
                             golden.parameters &&
                         kamerton::cryptography::sha256_hex(bytes_of(record)) ==
                             golden.record &&
                         digest_of(directory / "objects/ledger.json") ==
                             golden.ledger,
                     "seeded initialization lineage differs from the golden");
    }
  }
}

TEST_CASE("Should refuse tagged optimizer forms when init receives them") {
  const auto golden = golden_case("2a");
  const std::string training = bound_to_init(golden_configuration(golden));
  std::string graph_only = training;
  replace_object_member(
      graph_only, {.key = "optimizer_configuration", .replacement = "null"});
  const std::array<std::pair<std::string, bool>, 2U> tagged_forms{{
      {[&training] {
         std::string mutated = training;
         const std::string before = R"("beta_two":0.9990000128746033,)";
         mutated.replace(
             mutated.find(before), before.size(),
             before + R"("configuration_kind":"training_configuration",)");
         return mutated;
       }(),
       true},
      {[&graph_only] {
         std::string mutated = graph_only;
         const std::string before = R"("optimizer_configuration":null)";
         mutated.replace(
             mutated.find(before), before.size(),
             R"("optimizer_configuration":{"configuration_kind":"graph_only_configuration"})");
         return mutated;
       }(),
       false},
  }};
  for (const auto &[configuration, training_branch] : tagged_forms) {
    CAPTURE(training_branch);
    // Given: a golden configuration rewritten into a tagged optimizer form.
    const auto directory = process::case_directory("golden-tagged");
    std::filesystem::create_directories(directory / "objects");
    write_init_request(directory, configuration, golden, training_branch);
    // When: native::expect exercises the stated case inputs.
    // Then: the executable refuses it as a usage error.
    native::expect(process::run_executable(directory, "init", {},
                                           "objects/report.json") == 2,
                   "a tagged optimizer form was admitted");
  }
}

} // namespace
