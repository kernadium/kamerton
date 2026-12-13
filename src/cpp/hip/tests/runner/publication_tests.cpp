#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "../../source/runner/tensor_io_internal.hpp"
#include "kamerton/artifacts/error.hpp"
#include "runner_test_support.hpp"

namespace runner = kamerton::hip::runner;
namespace support = kamerton::hip::runner::test_support;

TEST_CASE("Should preserve BF16 cache output words when typed publication "
          "reads them") {
  // Given: already-stored BF16 words, including signed zero and a subnormal.
  namespace data = kamerton::dtypes;
  namespace pack = kamerton::tensorpack;
  const kamerton::configuration::TensorShape shape(
      std::array<std::uint64_t, 2U>{2U, 3U});
  const std::array<std::uint16_t, 6U> words{0x3F80U, 0xBF81U, 0x0000U,
                                            0x8000U, 0x0001U, 0x3F82U};
  std::vector<data::BFloat16> values;
  for (const auto word : words) {
    values.push_back(data::BFloat16::from_bits(word));
  }
  const data::OwnedTensor<data::BFloat16> original(values, shape);
  const auto record = pack::tensor_record("output", original);
  // When: publication reads the actual compute-store dtype without conversion.
  const auto decoded =
      runner::detail::read_tensor_record<data::BFloat16>(record, shape);
  // Then: every original word survives, and dtype/shape refusal remains
  // execution.
  CHECK(std::ranges::equal(decoded.values(), original.values()));
  CHECK_THROWS_AS(static_cast<void>(
                      runner::detail::read_tensor_record<float>(record, shape)),
                  runner::RunnerError);
  CHECK_THROWS_AS(
      static_cast<void>(runner::detail::read_tensor_record<data::BFloat16>(
          record, kamerton::configuration::TensorShape(
                      std::array<std::uint64_t, 2U>{3U, 2U}))),
      runner::RunnerError);
  const std::array<float, 2U> fp32_values{std::bit_cast<float>(0x3F80'8001U),
                                          std::bit_cast<float>(0x8000'0000U)};
  const kamerton::configuration::TensorShape fp32_shape(
      std::array<std::uint64_t, 1U>{2U});
  const data::OwnedTensor<float> fp32(
      std::vector<float>(fp32_values.begin(), fp32_values.end()), fp32_shape);
  const auto preserved = runner::detail::read_tensor_record<float>(
      pack::tensor_record("output", fp32), fp32_shape);
  for (std::size_t index = 0U; index < fp32_values.size(); ++index) {
    CHECK(std::bit_cast<std::uint32_t>(preserved.values()[index]) ==
          std::bit_cast<std::uint32_t>(fp32_values[index]));
  }
}

TEST_CASE(
    "Should publish the report last when authenticated outputs are complete") {
  // Given: a request-bound output, exact payload evidence, and canonical
  // report.
  const ::kamerton::contracts::protocol::RunnerRequest request =
      support::valid_request("forward", true);
  std::vector<::kamerton::artifacts::ArtifactPayload> outputs;
  outputs.emplace_back(request.expected_outputs().front(),
                       support::bytes("{\"value\":1}"));
  const runner::ExecutionResult result(
      0U, support::success_report(request, outputs), outputs);
  const ::kamerton::artifacts::PublicationPlan plan(
      request, {.request_directory = "/runner-fixture",
                .report_destination = "/runner-fixture/outputs/report.json"});
  support::MemoryWriter writer;

  // When: the complete create-once transaction is published.
  const ::kamerton::artifacts::PublicationReceipt receipt =
      runner::publish_artifacts(plan, result, writer);

  // Then: the output precedes the report commit marker and every receipt
  // verifies.
  REQUIRE(writer.writes().size() == 2U);
  CHECK(!writer.writes()[0].is_report());
  CHECK(writer.writes()[1].is_report());
  CHECK(receipt.artifacts().size() == 2U);
}

TEST_CASE("Should refuse publication when a final destination already exists") {
  // Given: an authenticated output-free result and an occupied final path.
  const ::kamerton::contracts::protocol::RunnerRequest request =
      support::valid_request("selftest");
  const runner::ExecutionResult result(0U, support::success_report(request),
                                       {});
  const ::kamerton::artifacts::PublicationPlan plan(
      request, {.request_directory = "/runner-fixture",
                .report_destination = "/runner-fixture/outputs/report.json"});
  support::MemoryWriter writer(true);

  // When: create-once preflight observes the occupied destination.
  support::expect_runner_error(
      [&] {
        static_cast<void>(runner::publish_artifacts(plan, result, writer));
      },
      runner::RunnerErrorCode::output_commit_failed);
  // Then: no publication is attempted and the commit refusal is stable.
  CHECK(writer.writes().empty());
}

TEST_CASE(
    "Should refuse publication when report identity differs from request") {
  // Given: a canonical report whose request digest was deliberately replaced.
  const ::kamerton::contracts::protocol::RunnerRequest request =
      support::valid_request("selftest");
  const std::vector<std::byte> report = support::success_report(request);
  std::string report_text;
  for (const auto value : report) {
    report_text.push_back(std::to_integer<char>(value));
  }
  report_text.replace(report_text.find(request.sha256()),
                      request.sha256().size(), std::string(64U, '0'));
  const runner::ExecutionResult result(0U, support::bytes(report_text), {});
  const ::kamerton::artifacts::PublicationPlan plan(
      request, {.request_directory = "/runner-fixture",
                .report_destination = "/runner-fixture/outputs/report.json"});
  support::MemoryWriter writer;

  // When: report authentication binds publication to the parsed request.
  support::expect_runner_error(
      [&] {
        static_cast<void>(runner::publish_artifacts(plan, result, writer));
      },
      runner::RunnerErrorCode::output_set_mismatch);
  // Then: the false identity is rejected before any writer call.
  CHECK(writer.writes().empty());
}

TEST_CASE("Should refuse an empty artifact payload when byte count must be "
          "positive") {
  // Given: a valid declared output and no artifact bytes.
  const ::kamerton::contracts::protocol::RunnerRequest request =
      support::valid_request("forward", true);

  // When: payload construction would encode the forbidden zero byte count.
  try {
    static_cast<void>(::kamerton::artifacts::ArtifactPayload(
        request.expected_outputs().front(), std::vector<std::byte>{}));
    FAIL("empty shared artifact payload was admitted");
  } catch (const ::kamerton::artifacts::ArtifactError &error) {
    // Then: the protocol artifact identity is rejected before publication.
    CHECK(error.code() ==
          ::kamerton::artifacts::ArtifactErrorCode::invalid_artifact);
  }
}
