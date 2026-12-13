#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstdint>
#include <set>
#include <span>
#include <string>
#include <type_traits>
#include <utility>

#include "../../../../test/current_configuration_test_support.hpp"
#include "../../../../test/process_test_support.hpp"
#include "../../../../test/protocol_json_test_support.hpp"
#include "../../../source/runner/application/application_internal.hpp"
#include "../../../source/runner/producer/producer_report.hpp"
#include "../../../source/runner/training/training_request.hpp"
#include "../../../source/runner/training/training_residency.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/dtypes/scalar_conversion.hpp"
#include "kamerton/kokkos/backend/rms_norm_forward.hpp"
#include "kamerton/kokkos/backend/softmax_cross_entropy_forward.hpp"
#include "kamerton/kokkos/runner/application.hpp"
#include "kamerton/kokkos/runner/runner_error.hpp"
#include "kamerton/kokkos/tensorpack/tensorpack.hpp"

namespace configuration = kamerton::configuration;
namespace protocol = kamerton::contracts::protocol;
namespace runner = kamerton::kokkos::runner;
namespace optimizer = kamerton::kokkos::optimizer;
namespace wire = protocol::detail;

namespace {

TEST_CASE(
    "Should report nonfinite exit three when mode-less Kokkos publishes no "
    "outputs") {
  // Given: one mode-less request and an observed nonfinite failure, no GPU
  // query.
  const std::string text =
      R"({"allow_substitution":false,"configuration":{},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[],"inputs":[],"output_directory":"outputs","request_id":"mode_less_nonfinite","requested_execution":{"accumulation_dtype":"fp32","backend_id":"kokkos_hip","compute_dtype":"fp32","configuration_id":"cpp_kokkos_rocm_gfx1151_fp32","device_id":"gfx1151","engine_id":"cpp_kokkos","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"project_owned_kokkos","storage_dtype":"fp32","target_id":"gpu"},"verb":"forward"})";
  const auto request = protocol::parse_request(
      std::as_bytes(std::span(text.data(), text.size())));
  // When: the actual Kokkos result composer receives the existing exit-3 class.
  const auto result = runner::detail::report_result(
      request, {},
      runner::ProtocolFailure{.exit_code = 3U,
                              .reason_code = "non_finite",
                              .message = "observed NaN"},
      {});
  const auto report = wire::parse_protocol_json(result.report_bytes());
  const auto &record = wire::require_object(report, "report");
  // Then: no undeclared mode or status appears and the failure publishes no
  // artifacts.
  CHECK(result.exit_code() == 3U);
  CHECK(wire::require_string(wire::required(record, "status", "report"),
                             "status") == "non_finite");
  CHECK(result.outputs().empty());
  CHECK(wire::require_object(
            wire::required(record, "resolved_execution", "report"), "execution")
            .names.size() == 11U);
}

TEST_CASE("Should retain fp32 statistic storage when bf16 Kokkos producers "
          "are selected") {
  namespace backend = kamerton::kokkos::backend;
  // Given: actual BF16 producer types, without initializing a GPU or allocating
  // device storage. The selected output dtype is fixed before execution.
  using Softmax = backend::BasicDeviceSoftmaxCrossEntropyForwardResult<
      backend::DeviceBFloat16>;
  using Normalization =
      backend::BasicDeviceRmsNormForwardResult<backend::DeviceBFloat16>;
  static_assert(std::is_same_v<backend::DeviceBFloat16Storage::value_type,
                               Kokkos::Experimental::bhalf_t>);
  static_assert(sizeof(backend::DeviceBFloat16Storage::value_type) == 2U);
  // When: the three actual retained-storage accessor types are inspected.
  using Probability = std::remove_cvref_t<
      decltype(std::declval<const Softmax &>().outputs().softmax_probability)>;
  using MeanSquare = std::remove_cvref_t<
      decltype(std::declval<const Normalization &>().mean_square())>;
  using InverseRoot =
      std::remove_cvref_t<decltype(std::declval<const Normalization &>()
                                       .inverse_root_mean_square())>;
  // Then: none uses the producer's 16-bit Kokkos bhalf_t BF16 compute storage.
  // Existing physical BF16 cache tests separately inspect serialized RMS
  // statistics.
  CHECK(std::is_same_v<typename Probability::value_type, float>);
  CHECK(std::is_same_v<typename MeanSquare::value_type, float>);
  CHECK(std::is_same_v<typename InverseRoot::value_type, float>);
}

TEST_CASE("Should retain unique ordered native source roots when a test-built "
          "Kokkos producer publishes its identity") {
  // Given: the actual configured build, not a fabricated producer record.
  const auto producer = runner::detail::producer_identity();
  const auto &source = wire::require_object(
      wire::required(wire::require_object(producer, "producer"), "source",
                     "producer"),
      "source");
  const auto &roots =
      wire::require_array(wire::required(source, "roots", "source"), "roots");
  std::set<std::string> retained;
  std::string previous;
  // When: each emitted root is read in producer order.
  // Then: exact consumed file paths are unique and ascending; neither shared
  // test support nor the actual configure helper is replaced by owner unions.
  for (const auto &root : roots) {
    const auto &path = wire::require_string(root, "root");
    CHECK(previous < path);
    retained.insert(path);
    previous = path;
  }
  CHECK(retained.size() == roots.size());
  CHECK(retained.contains("src/cpp/kokkos/tests/runner/transaction/"
                          "transaction_identity_tests.cpp"));
  for (const std::string_view required :
       kamerton::test::process::shared_producer_source_roots) {
    CHECK(retained.contains(std::string(required)));
  }
  for (const std::string_view excluded :
       kamerton::test::process::excluded_producer_source_directories) {
    CHECK_FALSE(retained.contains(std::string(excluded)));
  }
}

protocol::RunnerRequest private_selftest_request() {
  const auto residency = runner::detail::proposed_training_state_residency();
  const auto &first = wire::require_array(residency, "routes").front();
  const auto &execution = wire::required(wire::require_object(first, "row"),
                                         "resolved_execution", "row");
  auto document = wire::parse_protocol_json(configuration::test_support::bytes(
      R"({"contract_id":"kamerton:engine_protocol:1.0","request_id":"private_failure_control","verb":"selftest","output_directory":"outputs","requested_execution":{},"allow_substitution":false,"configuration":{},"inputs":[],"expected_outputs":[]})"));
  auto &object = std::get<wire::JsonObject>(document.storage);
  const auto found = std::ranges::find(object.names, "requested_execution");
  object.values[static_cast<std::size_t>(found - object.names.begin())] =
      wire::parse_protocol_json(wire::canonicalize_protocol_json(execution));
  return protocol::parse_request(wire::canonicalize_protocol_json(document));
}
protocol::ContentIdentity content(std::string role, float value) {
  const std::array records{kamerton::kokkos::tensorpack::TensorRecord(
      role, kamerton::contracts::ElementDataType::binary32, {1U},
      kamerton::test::binary32_payload(value))};
  const auto payload = kamerton::kokkos::tensorpack::write_tensor_pack(
      records, {.maximum_file_bytes = 1024U,
                .maximum_tensor_count = 1U,
                .maximum_total_payload_bytes = 4U});
  return {std::move(role), "kamerton:tensorpack:1.0",
          "application/vnd.kamerton.tensorpack.v1",
          std::to_string(payload.size()),
          kamerton::cryptography::sha256_hex(payload)};
}

protocol::ContentIdentity
freeze(std::string_view text = R"({"frozen_cohort_ordinals":[]})") {
  return {"freeze_selection",
          std::string(protocol::engine_protocol_contract_id),
          "application/json", std::to_string(text.size()),
          kamerton::cryptography::sha256_hex(
              configuration::test_support::bytes(text))};
}

wire::JsonObject cache_report(const protocol::ContentIdentity &input,
                              std::string path = "source/input.tensorpack") {
  const protocol::ArtifactReference reference(input.name, input.contract_id,
                                              input.media_type, std::move(path),
                                              input.byte_count, input.sha256);
  return {.names = {"inputs"},
          .values = {{.storage = wire::JsonValue::Array{
                          protocol::artifact_reference_json(reference)}}}};
}

wire::JsonValue cache_snapshot(const protocol::ContentIdentity &input) {
  return {.storage = wire::JsonObject{
              .names = {"input_artifact_identities"},
              .values = {{.storage = wire::JsonValue::Array{
                              protocol::content_identity_json(input)}}}}};
}

TEST_CASE("Should preserve original FP32 cache authority when BF16 stores "
          "cannot reconstruct the input") {
  // Given: an exact BF16 value and distinct FP32 values that round to BF16 1.
  const std::array values{0.75F, 0x1.001p0F, 0x1.002p0F};
  const auto rounded = [](float value) {
    return kamerton::dtypes::convert_scalar(
        std::bit_cast<std::uint64_t>(static_cast<double>(value)),
        kamerton::dtypes::BFloat16Bits{});
  };
  CHECK(rounded(values[1U]) == 0x3f80U);
  CHECK(rounded(values[1U]) == rounded(values[2U]));
  CHECK(content("input", values[1U]) != content("input", values[2U]));
  for (const float value : values) {
    CAPTURE(value);
    const auto input = content("input", value);
    const auto snapshot = cache_snapshot(input);
    // When: the cache consumer joins the original report and snapshot, not
    // a serialization of the rounded compute tensor.
    const auto retained = runner::detail::original_cache_input_identity(
        cache_report(input), snapshot);
    // Then: every original content field survives exactly; relocation does
    // not affect the authenticated identity.
    CHECK(retained == input);
    CHECK(runner::detail::original_cache_input_identity(
              cache_report(input, "relocated/input.tensorpack"), snapshot) ==
          input);
  }
}

TEST_CASE("Should refuse cache authority when original report and snapshot "
          "identities differ") {
  // Given: a nonrepresentable original FP32 value and its producer reference.
  const auto input = content("input", 0x1.001p0F);
  const auto report = cache_report(input);
  std::array changed{content("input", 0x1.002p0F), input, input, input, input};
  changed[1U].byte_count = "8";
  changed[2U].name = "target";
  changed[3U].contract_id = "kamerton:other:1.0";
  changed[4U].media_type = "application/octet-stream";
  for (const auto &identity : changed) {
    CAPTURE(identity.name);
    CAPTURE(identity.byte_count);
    CAPTURE(identity.sha256);
    // When: any original field is changed, even if BF16 stored bits agree.
    try {
      static_cast<void>(runner::detail::original_cache_input_identity(
          report, cache_snapshot(identity)));
      FAIL("foreign original cache input identity was accepted");
    } catch (const runner::RunnerError &error) {
      // Then: authentication refuses before cache adoption or numerical work.
      CHECK(error.code() == runner::RunnerErrorCode::invalid_artifact);
    }
  }
  auto snapshot = cache_snapshot(input);
  auto &object = std::get<wire::JsonObject>(snapshot.storage);
  auto &identities =
      std::get<wire::JsonValue::Array>(object.values[0U].storage);
  identities.clear();
  CHECK_THROWS_AS(
      static_cast<void>(
          runner::detail::original_cache_input_identity(report, snapshot)),
      runner::RunnerError);
  identities.push_back(protocol::content_identity_json(input));
  identities.push_back(protocol::content_identity_json(input));
  CHECK_THROWS_AS(
      static_cast<void>(
          runner::detail::original_cache_input_identity(report, snapshot)),
      runner::RunnerError);
}

TEST_CASE("Should bind isolated and monolithic identities when original "
          "content agrees") {
  // Given: authenticated content projections with phase-local role spellings.
  const auto configuration = configuration::test_support::admit(
      configuration::test_support::training_text);
  const auto input = content("input", 0.75F);
  const auto target = content("target", 0.25F);
  auto train_input = input;
  auto train_target = target;
  train_input.name = "step_00000000_input";
  train_target.name = "step_00000000_target";

  // When: each phase projects its original content into the semantic identity.
  const auto isolated = runner::detail::transaction_identity(
      configuration, input, target, freeze());
  const auto train_step = runner::detail::transaction_identity(
      configuration, input, target, freeze());
  const auto train = runner::detail::transaction_identity(
      configuration, train_input, train_target, freeze());
  // Then: phase-local role spelling cannot change the transaction identity.
  CHECK(isolated.value() == train_step.value());
  CHECK(isolated.value() == train.value());
}

TEST_CASE("Should preserve original target and freeze authority when BF16 "
          "stores agree") {
  // Given: distinct original FP32 values that both round to BF16 1.0.
  const auto configuration = configuration::test_support::admit(
      configuration::test_support::training_text);
  const auto input = content("input", 0.75F);
  const auto target = content("target", 0x1.001p0F);
  const auto changed_target = content("target", 0x1.002p0F);
  // When: the original target and control content are projected before
  // rounding.
  const auto original = runner::detail::transaction_identity(
      configuration, input, target, freeze());
  // Then: each original content field remains independently binding.
  CHECK(runner::detail::transaction_identity(configuration, input,
                                             changed_target, freeze())
            .value() != original.value());
  const auto changed_freeze = freeze(R"({"frozen_cohort_ordinals":["0"]})");
  CHECK(runner::detail::transaction_identity(configuration, input, target,
                                             changed_freeze)
            .value() != original.value());
  auto changed_count = target;
  changed_count.byte_count = "8";
  CHECK(runner::detail::transaction_identity(configuration, input,
                                             changed_count, freeze())
            .value() != original.value());
}

TEST_CASE("Should refuse before numerical work when transaction identity is "
          "malformed") {
  // Given: a semantic identifier outside the closed digest grammar.
  const std::string malformed = "not_a_sha256";
  // When: admission attempts to construct the required semantic value.
  const auto admit = [&] {
    return optimizer::OptimizerTransactionIdentity(malformed);
  };
  // Then: a typed refusal occurs without any device initialization or math.
  CHECK_THROWS_AS(admit(), optimizer::OptimizerError);
}

TEST_CASE("Should name the reached route when an admitted private branch is "
          "unimplemented") {
  // Given: a valid private selftest request, without public selftest
  // activation.
  const auto request = private_selftest_request();
  // When: ordinary dispatch reaches the engine-owned unimplemented branch.
  const auto result = runner::execute_request(request, {});
  const auto directory =
      kamerton::test::process::case_directory("kokkos-unimplemented-report");
  kamerton::test::process::write_fixture(directory / "report.json",
                                         result.report_bytes());
  // Then: the current closed JSON shape names the actual reached route and
  // remains failure, never capability refusal or a numerical selftest PASS.
  const auto checked = kamerton::test::expect_failed_execution_report(
      result, 1, "operation_not_implemented");
  CHECK(wire::require_string(
            wire::required(checked.error, "reached_route", "error"), "route") ==
        "cpp_kokkos.selftest");
  CHECK(wire::parse_requested_execution(
            wire::required(checked.root, "requested_execution", "report")) ==
        request.requested_execution());
  CHECK(wire::parse_requested_execution(
            wire::required(checked.root, "resolved_execution", "report")) ==
        request.requested_execution());
  auto document = wire::parse_protocol_json(result.report_bytes());
  const auto &report = wire::require_object(document, "report");
  auto &requested = std::get<wire::JsonObject>(
      kamerton::test::mutable_field(document, "requested_execution").storage);
  requested.values.front().storage =
      std::string("changed_only_in_requested_copy");
  CHECK(wire::parse_requested_execution(
            wire::required(report, "resolved_execution", "report")) ==
        request.requested_execution());
}

TEST_CASE("Should reject invalid failure shapes when callers cannot supply "
          "capability or success facts") {
  // Given: a valid request and neighboring mutations of the closed error shape.
  const auto request = private_selftest_request();
  const std::array failures{
      runner::ProtocolFailure{0U, "failure", "message"},
      runner::ProtocolFailure{5U, "failure", "message"},
      runner::ProtocolFailure{1U, "", "message"},
      runner::ProtocolFailure{1U, "failure", ""},
      runner::ProtocolFailure{1U, "operation_not_implemented", "message"},
      runner::ProtocolFailure{2U, "operation_not_implemented", "message",
                              "cpp_kokkos.selftest"},
      runner::ProtocolFailure{1U, "operation_not_implemented", "message", ""},
      runner::ProtocolFailure{1U, "execution_failed", "message",
                              "cpp_kokkos.selftest"},
  };
  // When: each invalid value attempts to enter the ordinary failure builder.
  for (const auto &failure : failures) {
    CAPTURE(failure.exit_code);
    CAPTURE(failure.reason_code);
    try {
      static_cast<void>(runner::failure_result(request, failure));
      FAIL("invalid failure shape was accepted");
    } catch (const runner::RunnerError &error) {
      // Then: all refuse with the engine's typed shape error before
      // publication.
      CHECK(error.code() == runner::RunnerErrorCode::invalid_operation_shape);
    }
  }
}
} // namespace
