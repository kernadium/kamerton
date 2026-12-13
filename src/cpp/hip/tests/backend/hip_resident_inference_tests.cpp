#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../source/backend/hip_device/hip_device_resources.hpp"
#include "../../source/backend/residual_graph/residual_graph_inference.hpp"
#include "../../source/backend/residual_graph/residual_graph_inference_storage.hpp"
#include "hip_device_test_support.hpp"
#include "kamerton/hip/engine/engine_error.hpp"

namespace {
namespace backend = kamerton::hip::backend;
namespace configuration = kamerton::configuration;
namespace dtypes = kamerton::dtypes;
namespace support = backend::test_support;

class InferenceGraph final {
public:
  std::array<float, 4U> identity{1.0003F, 0.0F, 0.0F, 1.0F};

  InferenceGraph() {
    const auto weight =
        support::contiguous(identity, std::array<std::uint64_t, 2U>{2U, 2U});
    blocks_.push_back({.normalization_scale = support::contiguous(
                           scale_, std::array<std::uint64_t, 1U>{2U}),
                       .up_projection_weight = weight,
                       .gate_projection_weight = weight,
                       .down_projection_weight = weight});
  }

  dtypes::TensorView<float> input() const {
    return support::contiguous(input_values_,
                               std::array<std::uint64_t, 2U>{2U, 2U});
  }

  backend::DeviceOutputProjectedResidualGraphForwardRequest
  request(const dtypes::TensorView<float> &input, bool bias) const {
    return {.graph = {.graph = {.input = input,
                                .input_projection_weight = support::contiguous(
                                    identity,
                                    std::array<std::uint64_t, 2U>{2U, 2U}),
                                .blocks = blocks_,
                                .rms_epsilon = 0.25},
                      .final_normalization_scale = support::contiguous(
                          scale_, std::array<std::uint64_t, 1U>{2U})},
            .output_projection_weight = support::contiguous(
                head_, std::array<std::uint64_t, 2U>{3U, 2U}),
            .output_projection_bias =
                bias ? std::optional(support::contiguous(
                           bias_, std::array<std::uint64_t, 1U>{3U}))
                     : std::nullopt};
  }

private:
  std::array<float, 4U> input_values_{0.25F, -0.5F, 0.75F, 0.125F};
  std::array<float, 2U> scale_{1.0F, 1.0F};
  std::array<float, 6U> head_{1.0F, 0.0F, 0.0F, 1.0F, 0.5F, -0.5F};
  std::array<float, 3U> bias_{0.25F, -0.5F, 0.75F};
  std::vector<backend::DeviceResidualBlockParameters> blocks_;
};

void require_publication_downloads(const backend::DeviceTransferLedger &before,
                                   const backend::DeviceTransferLedger &after,
                                   std::uint64_t output_bytes,
                                   std::uint64_t input_and_weight_conversions) {
  const auto index = static_cast<std::size_t>(
      backend::DeviceTransferKind::diagnostic_download);
  const auto status_bytes = sizeof(std::uint32_t);
  if (after.transfer_count.at(index) - before.transfer_count.at(index) !=
          2U + input_and_weight_conversions ||
      after.byte_count.at(index) - before.byte_count.at(index) !=
          output_bytes + status_bytes * (1U + input_and_weight_conversions)) {
    throw std::runtime_error("publication download ledger differs");
  }
}

void exercise_owner(bool bias) {
  const std::array<std::array<float, 4U>, 4U> inputs{
      {{0.25F, -0.5F, 0.75F, 0.125F},
       {-0.25F, 0.5F, 0.125F, 0.75F},
       {0.5F, 0.25F, -0.75F, 0.125F},
       {-0.5F, -0.25F, 0.75F, 0.125F}}};
  InferenceGraph graph;
  const auto first = support::contiguous(inputs.front(),
                                         std::array<std::uint64_t, 2U>{2U, 2U});
  const auto execution = support::bf16_device_execution();
  backend::DeviceResidentInferenceOwner owner(graph.request(first, bias),
                                              execution);
  const auto weight_bytes = owner.resident_weight_bytes();
  const auto prepared_problems = owner.prepared_matrix_problem_count();
  CHECK(prepared_problems != 0U);
  const auto uploads = static_cast<std::size_t>(
      backend::DeviceTransferKind::state_admission_upload);
  for (std::size_t ordinal = 0U; ordinal < 8U; ++ordinal) {
    const auto input = support::contiguous(
        inputs[ordinal % inputs.size()], std::array<std::uint64_t, 2U>{2U, 2U});
    const auto before = owner.launched_projection_count();
    const auto transfers = backend::detail::graph_transfer_ledger();
    const auto actual = owner.predict(input);
    CHECK(owner.prepared_matrix_problem_count() == prepared_problems);
    const auto completed_transfers = backend::detail::graph_transfer_ledger();
    CHECK(completed_transfers.allocations == transfers.allocations);
    // The existing actual HIP-copy ledger observes only this call's input,
    // never a weight upload hidden behind a stable owner/view identity.
    CHECK(completed_transfers.transfer_count.at(uploads) -
              transfers.transfer_count.at(uploads) ==
          1U);
    CHECK(completed_transfers.byte_count.at(uploads) -
              transfers.byte_count.at(uploads) ==
          inputs.front().size() * sizeof(float));
    const auto output_bytes = 6U * 2U;
    CHECK_NOTHROW(require_publication_downloads(transfers, completed_transfers,
                                                output_bytes, 1U));
    backend::detail::require_inference_projection_count(
        owner.launched_projection_count() - before, 1U);
    const auto cold_transfers = backend::detail::graph_transfer_ledger();
    const auto cold = support::device_executor().graph_output(
        graph.request(input, bias), std::nullopt, execution);
    CHECK_NOTHROW(require_publication_downloads(
        cold_transfers, backend::detail::graph_transfer_ledger(), output_bytes,
        8U + (bias ? 1U : 0U)));
    support::require_bitwise_repeat(actual.output.values(),
                                    cold.output.values(),
                                    "resident inference output");
    CHECK_FALSE(actual.loss.has_value());
    CHECK(owner.resident_weight_bytes() == weight_bytes);
  }
  CHECK(owner.completed_forward_count() == 8U);
  CHECK(owner.launched_projection_count() == 40U);
  const auto elements = 26U + (bias ? 3U : 0U);
  const auto buffers = 7U + (bias ? 1U : 0U);
  CHECK(weight_bytes == elements * 6U + buffers * sizeof(std::uint32_t));
  const auto snapshot = owner.predict(first);
  graph.identity[0U] = 0.0F;
  const auto before_mutation_prediction =
      backend::detail::graph_transfer_ledger();
  const auto unchanged = owner.predict(first);
  support::require_bitwise_repeat(
      snapshot.output.values(), unchanged.output.values(),
      "resident weights snapshot after source mutation");
  CHECK(backend::detail::graph_transfer_ledger().transfer_count.at(uploads) -
            before_mutation_prediction.transfer_count.at(uploads) ==
        1U);
}

TEST_CASE("Should reject publication accounting when the status download is "
          "omitted") {
  // Given: the same control used for actual cold and resident GPU publications.
  backend::DeviceTransferLedger before{};
  backend::DeviceTransferLedger after{};
  const auto index = static_cast<std::size_t>(
      backend::DeviceTransferKind::diagnostic_download);
  after.transfer_count.at(index) = 2U;
  after.byte_count.at(index) = 6U * sizeof(float) + sizeof(std::uint32_t);
  CHECK_NOTHROW(require_publication_downloads(before, after, 24U, 0U));

  // When: a broken publication path omits its actual status-copy count and
  // bytes.
  --after.transfer_count.at(index);
  after.byte_count.at(index) -= sizeof(std::uint32_t);

  // Then: an otherwise correct output download cannot hide the missing
  // transfer.
  CHECK_THROWS_AS(require_publication_downloads(before, after, 24U, 0U),
                  std::runtime_error);
}

TEST_CASE(
    "Should keep actual resident weights when distinct forward inputs cycle") {
  // Given: the admitted BF16 vendor route, with either output head.
  // When: each owner evaluates four distinct inputs twice through resident
  // scratch without new graph-buffer allocations.
  for (const bool bias : {false, true}) {
    CAPTURE(bias);
    exercise_owner(bias);
  }
  // Then: actual projection counts, bitwise outputs and immutable device
  // storage agree, including retained BF16 conversion staging and status.
}

TEST_CASE("Should refuse missing projection work when output reuse skips "
          "actual execution") {
  // Given: a real completed prediction leaves actual output in owner scratch.
  InferenceGraph graph;
  const auto input = graph.input();
  backend::DeviceResidentInferenceOwner owner(graph.request(input, false),
                                              support::bf16_device_execution());
  static_cast<void>(owner.predict(input));
  // When: the native execution seam is planted to reuse those bytes.
  owner.inject_output_reuse_once();
  support::require_backend_error(
      [&] { static_cast<void>(owner.predict(input)); },
      backend::DeviceBackendErrorCode::runtime_failure);
  // Then: the real launch witness refuses publication without inventing work.
  CHECK(owner.launched_projection_count() == 5U);
  CHECK(owner.completed_forward_count() == 1U);
}

TEST_CASE("Should keep published resident outputs after scratch reuse when "
          "owner is destroyed") {
  // Given: both output heads on the admitted BF16 route return independently
  // owned tensors.
  InferenceGraph graph;
  const std::array<float, 4U> changed{0.5F, 0.25F, -0.75F, 0.125F};
  const auto input =
      support::contiguous(changed, std::array<std::uint64_t, 2U>{2U, 2U});
  for (const bool bias : {false, true}) {
    CAPTURE(bias);
    std::vector<float> expected;
    const auto retained = [&] {
      backend::DeviceResidentInferenceOwner owner(
          graph.request(graph.input(), bias), support::bf16_device_execution());
      auto published = owner.predict(graph.input());
      expected.assign(published.output.values().begin(),
                      published.output.values().end());
      // When: another prediction reuses all resident staging, then the owner
      // dies.
      const auto later = owner.predict(input);
      CHECK(published.output.values().data() != later.output.values().data());
      support::require_bitwise_repeat(published.output.values(), expected,
                                      "retained output across prediction");
      return published;
    }();
    // Then: no returned tensor borrows the freed resident publication buffer.
    support::require_bitwise_repeat(retained.output.values(), expected,
                                    "retained output after owner destruction");
  }
}

TEST_CASE("Should admit BF16 publication code capacity before resident "
          "allocation when sizing host memory") {
  // Given: this fixture has four input and six output elements, with one block.
  const backend::detail::DeviceContext device;
  InferenceGraph graph;
  using backend::detail::resident_inference_internal::InferenceScratch;
  for (const bool bias : {false, true}) {
    CAPTURE(bias);
    const auto request = graph.request(graph.input(), bias);
    const auto execution = support::device_execution(
        "hipblaslt", configuration::NumericDataType::bf16);
    backend::DeviceResidentInferenceOwner observed(request, execution);
    const auto resources = observed.preparation_resources();
    const auto weights = (26U + (bias ? 3U : 0U)) * 6U +
                         (7U + (bias ? 1U : 0U)) * sizeof(std::uint32_t);
    // 32 intermediate/input compute elements, status, head and input
    // conversion.
    const auto scratch_device = 32U * 2U + sizeof(std::uint32_t) +
                                6U * (bias ? 6U : 2U) + 4U * sizeof(float) +
                                sizeof(std::uint32_t);
    const auto metadata =
        sizeof(InferenceScratch) +
        sizeof(backend::detail::OutputOnlyBlockBuffers) +
        sizeof(std::unique_ptr<backend::detail::OutputOnlyBlockBuffers>);
    const auto resident =
        metadata + 4U * sizeof(float) + 6U * sizeof(std::uint16_t) +
        sizeof(backend::detail::StagedResidualBlockParameters) +
        (device.is_integrated() ? weights + scratch_device : 0U);
    const auto staged = (30U + (bias ? 3U : 0U)) * sizeof(float) +
                        sizeof(backend::detail::StagedResidualBlockParameters) +
                        (device.is_integrated() ? weights : 0U);
    const auto expected = std::max(staged, resident);
    REQUIRE(resident > staged);
    CHECK(resources.known_host_bytes_without_workspace == expected);
    const auto allocations =
        backend::detail::graph_transfer_ledger().allocations;
    // When: the limit omits exactly the retained six BF16 publication codes.
    try {
      backend::DeviceResidentInferenceOwner refused(
          request, execution,
          kamerton::hip::engine::capacity::MaterializationLimit{
              expected - 6U * sizeof(std::uint16_t),
              "TEST_ONLY:publication-codes-omitted"});
      FAIL("publication-inclusive capacity must refuse");
    } catch (const kamerton::hip::engine::EngineError &error) {
      CHECK(error.code() ==
            kamerton::hip::engine::EngineErrorCode::allocation_failed);
    }
    // Then: admission refused before graph buffers or publication scratch
    // exist.
    CHECK(backend::detail::graph_transfer_ledger().allocations == allocations);
    backend::DeviceResidentInferenceOwner accepted(
        request, execution,
        kamerton::hip::engine::capacity::MaterializationLimit{
            resources.known_host_bytes,
            "TEST_ONLY:publication-inclusive-peak"});
    CHECK(accepted.preparation_resources().known_host_bytes ==
          resources.known_host_bytes);
  }
}

TEST_CASE("Should refuse resident preparation when the host limit is below "
          "known copies") {
  // Given: a bounded actual graph and an injected one-byte capacity limit.
  InferenceGraph graph;
  const auto input = graph.input();
  const auto allocations = backend::detail::graph_transfer_ledger().allocations;
  // When: the actual owner enters preparation, not a standalone estimate test.
  try {
    backend::DeviceResidentInferenceOwner owner(
        graph.request(input, false), support::bf16_device_execution(),
        kamerton::hip::engine::capacity::MaterializationLimit{
            1U, "TEST_ONLY:limit"});
    FAIL("known copies must refuse before preparation");
  } catch (const kamerton::hip::engine::EngineError &error) {
    CHECK(error.code() ==
          kamerton::hip::engine::EngineErrorCode::allocation_failed);
  }
  // Then: none of the counted graph-buffer copies has been allocated.
  CHECK(backend::detail::graph_transfer_ledger().allocations == allocations);
}

TEST_CASE("Should retain completed count when an input refuses before graph "
          "execution") {
  // Given: an initialized weights-only owner and a different input shape.
  InferenceGraph graph;
  const auto input = graph.input();
  backend::DeviceResidentInferenceOwner owner(graph.request(input, false),
                                              support::bf16_device_execution());
  const std::array<float, 4U> values{0.25F, -0.5F, 0.75F, 0.125F};
  const auto wrong =
      support::contiguous(values, std::array<std::uint64_t, 2U>{1U, 4U});
  // When: the mismatched batch cannot execute any graph projection.
  support::require_kernel_error(
      [&] { static_cast<void>(owner.predict(wrong)); },
      kamerton::hip::kernels::KernelErrorCode::dimension_mismatch);
  // Then: no completed evaluation or projection is invented.
  CHECK(owner.completed_forward_count() == 0U);
  CHECK(owner.launched_projection_count() == 0U);
}

TEST_CASE("Should preserve resident weights when a later input is nonfinite") {
  // Given: a successful resident graph and a new nonfinite input batch.
  InferenceGraph graph;
  const auto input = graph.input();
  backend::DeviceResidentInferenceOwner owner(graph.request(input, false),
                                              support::bf16_device_execution());
  const auto original = owner.predict(input);
  const std::array<float, 4U> invalid{std::numeric_limits<float>::quiet_NaN(),
                                      -0.5F, 0.75F, 0.125F};
  const auto nonfinite =
      support::contiguous(invalid, std::array<std::uint64_t, 2U>{2U, 2U});

  // When: operand admission fails before any subsequent graph projection.
  support::require_nonfinite_error(
      [&] { static_cast<void>(owner.predict(nonfinite)); });

  // Then: no completion is invented and the same resident snapshot remains
  // usable.
  CHECK(owner.completed_forward_count() == 1U);
  CHECK(owner.launched_projection_count() == 5U);
  const auto repeated = owner.predict(input);
  support::require_bitwise_repeat(original.output.values(),
                                  repeated.output.values(),
                                  "prediction after nonfinite refusal");
  CHECK(owner.completed_forward_count() == 2U);
}

} // namespace
