// The zero-workspace and capacity fixtures are gfx1151/integrated-memory only.
// Off-target runs report that scope and the observed device, never a fake skip.
#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <span>
#include <string>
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

std::string fixture_scope(const backend::detail::DeviceContext &device) {
  return "requires gfx1151 with integrated memory; observed architecture=" +
         device.architecture() + "; memory_kind=" +
         (device.is_integrated() ? "integrated" : "discrete");
}

void require_fixture_device(const backend::detail::DeviceContext &device) {
  REQUIRE_MESSAGE(
      (device.architecture().starts_with("gfx1151") && device.is_integrated()),
      fixture_scope(device));
}

class PreparationGraph final {
public:
  PreparationGraph(std::uint64_t rows, std::uint64_t input_width,
                   std::uint64_t model_width,
                   std::array<std::uint64_t, 2U> intermediate_widths,
                   std::uint64_t output_width)
      : rows_(rows), input_width_(input_width), model_width_(model_width),
        widths_(intermediate_widths), output_width_(output_width),
        input_(rows * input_width, 0.125F),
        projection_(model_width * input_width, 0.0078125F),
        scale_(model_width, 1.0F),
        head_(output_width * model_width, 0.015625F) {
    for (std::size_t index = 0U; index < widths_.size(); ++index) {
      up_[index].assign(widths_[index] * model_width_, 0.0078125F);
      gate_[index].assign(widths_[index] * model_width_, 0.00390625F);
      down_[index].assign(model_width_ * widths_[index], -0.00390625F);
      blocks_.push_back({
          .normalization_scale = vector_view(scale_),
          .up_projection_weight =
              matrix_view(up_[index], widths_[index], model_width_),
          .gate_projection_weight =
              matrix_view(gate_[index], widths_[index], model_width_),
          .down_projection_weight =
              matrix_view(down_[index], model_width_, widths_[index]),
      });
    }
  }

  [[nodiscard]] dtypes::TensorView<float> input() const {
    return matrix_view(input_, rows_, input_width_);
  }

  [[nodiscard]] backend::DeviceOutputProjectedResidualGraphForwardRequest
  request() const {
    return {
        .graph = {.graph = {.input = input(),
                            .input_projection_weight = matrix_view(
                                projection_, model_width_, input_width_),
                            .blocks = blocks_,
                            .rms_epsilon = 0.25},
                  .final_normalization_scale = vector_view(scale_)},
        .output_projection_weight =
            matrix_view(head_, output_width_, model_width_),
        .output_projection_bias = std::nullopt,
    };
  }

private:
  static dtypes::TensorView<float> matrix_view(const std::vector<float> &values,
                                               std::uint64_t rows,
                                               std::uint64_t columns) {
    return dtypes::TensorView<float>::contiguous(
        values, configuration::TensorShape(std::array{rows, columns}));
  }
  static dtypes::TensorView<float>
  vector_view(const std::vector<float> &values) {
    return dtypes::TensorView<float>::contiguous(
        values, configuration::TensorShape(
                    std::array{static_cast<std::uint64_t>(values.size())}));
  }
  std::uint64_t rows_;
  std::uint64_t input_width_;
  std::uint64_t model_width_;
  std::array<std::uint64_t, 2U> widths_;
  std::uint64_t output_width_;
  std::vector<float> input_, projection_, scale_, head_;
  std::array<std::vector<float>, 2U> up_, gate_, down_;
  std::vector<backend::DeviceResidualBlockParameters> blocks_;
};

configuration::ExecutionConfiguration prepared_execution() {
  return support::device_execution("hipblaslt",
                                   configuration::NumericDataType::bf16);
}

TEST_CASE("Should reuse exact BF16 publication scratch without aliasing "
          "output when overwriting admitted code span") {
  // Given: fixed resident scratch, with no publication codes for binary32
  // storage.
  PreparationGraph graph(2U, 3U, 5U, {7U, 11U}, 13U);
  const auto prepared =
      backend::detail::prepare_output_projected_graph(graph.request());
  using backend::detail::ComputeStorage;
  using backend::detail::resident_inference_internal::InferenceScratch;
  InferenceScratch fp32(prepared, ComputeStorage::binary32);
  CHECK(fp32.publication_codes.empty());
  InferenceScratch bf16(prepared, ComputeStorage::bfloat16);
  REQUIRE(bf16.publication_codes.size() == 26U);
  auto *const address = bf16.publication_codes.data();
  backend::detail::DeviceContext device;
  backend::detail::DeviceComputeBuffer output(26U, ComputeStorage::bfloat16);
  std::array<float, 26U> values{}, borrowed{}, cold{};
  // When: successive publications overwrite the same admitted code span.
  for (const float value : {1.0003F, -2.125F, -0.0F}) {
    values.fill(value);
    output.upload(values, device.stream());
    output.download(borrowed, bf16.publication_codes, device.stream());
    output.download(cold, device.stream());
    // Then: the cold and borrowed paths widen identical actual BF16 stores.
    CHECK(bf16.publication_codes.data() == address);
    support::require_bitwise_repeat(borrowed, cold, "reused publication codes");
  }
  bf16.publication_codes.front() = 0U;
  support::require_bitwise_repeat(borrowed, cold, "independent widened output");
  // Wrong output, short/empty/long scratch and FP32 storage refuse, not resize.
  std::array<std::uint16_t, 27U> oversized{};
  const auto codes = std::span<std::uint16_t>(bf16.publication_codes);
  const auto allocations = backend::detail::graph_transfer_ledger().allocations;
  for (const auto invalid : {codes.first(0U), codes.first(25U),
                             std::span<std::uint16_t>(oversized)}) {
    CHECK_THROWS_AS(output.download(borrowed, invalid, device.stream()),
                    backend::DeviceBackendError);
  }
  CHECK_THROWS_AS(output.download(std::span<float>(borrowed).first(25U), codes,
                                  device.stream()),
                  backend::DeviceBackendError);
  CHECK_THROWS_AS(fp32.output.download(borrowed, codes, device.stream()),
                  backend::DeviceBackendError);
  CHECK(bf16.publication_codes.data() == address);
  CHECK(backend::detail::graph_transfer_ledger().allocations == allocations);
}

void require_stable_prediction(
    backend::DeviceResidentInferenceOwner &owner, const PreparationGraph &graph,
    const backend::DeviceGraphOutputResult &expected) {
  const auto resources = owner.preparation_resources().matrix;
  const auto problems = owner.prepared_matrix_problem_count();
  for (const auto round : {0U, 1U}) {
    CAPTURE(round);
    const auto allocations =
        backend::detail::graph_transfer_ledger().allocations;
    const auto actual = owner.predict(graph.input());
    support::require_bitwise_repeat(actual.output.values(),
                                    expected.output.values(),
                                    "prepared resident prediction");
    CHECK(backend::detail::graph_transfer_ledger().allocations == allocations);
    CHECK(owner.prepared_matrix_problem_count() == problems);
    const auto after = owner.preparation_resources().matrix;
    CHECK(after.preparation_attempts == resources.preparation_attempts);
    CHECK(after.reserved_workspace_bytes == resources.reserved_workspace_bytes);
    CHECK(after.workspace_address == resources.workspace_address);
    CHECK(after.workspace_allocations == resources.workspace_allocations);
    CHECK(after.workspace_execution_count >
          resources.workspace_execution_count);
    CHECK(after.workspace_argument_mismatches == 0U);
  }
  CHECK(owner.completed_forward_count() == 2U);
  CHECK(owner.launched_projection_count() == 16U);
}

TEST_CASE("Should prepare every resident projection when all graph widths "
          "differ") {
  // Given: raw input, model, both intermediate and head widths all differ.
  PreparationGraph graph(4U, 3U, 5U, {7U, 11U}, 13U);
  backend::DeviceResidentInferenceOwner owner(graph.request(),
                                              prepared_execution());
  const auto cold = support::device_executor().graph_output(
      graph.request(), std::nullopt, prepared_execution());
  // When: both real predictions execute after load-time preparation.
  require_stable_prediction(owner, graph, cold);
  // Then: neither a shape swap nor a missing preparation hides behind equal
  // widths; no vendor search or allocation occurs inside either prediction.
}

TEST_CASE("Should retain one injected workspace when resident predictions "
          "execute unchanged vendor methods") {
  // Given: a real graph whose ordinary selected methods require zero workspace.
  // N is a resource-only construction injection, not a selected-method claim.
  const backend::detail::DeviceContext device;
  require_fixture_device(device);
  PreparationGraph graph(4U, 3U, 5U, {7U, 11U}, 13U);
  auto allocations = backend::detail::graph_transfer_ledger().allocations;
  backend::DeviceResidentInferenceOwner ordinary(graph.request(),
                                                 prepared_execution());
  const auto ordinary_load_allocations =
      backend::detail::graph_transfer_ledger().allocations - allocations;
  REQUIRE_MESSAGE(
      ordinary.preparation_resources().matrix.required_workspace_bytes == 0U,
      fixture_scope(device));
  CHECK(ordinary.preparation_resources().matrix.workspace_allocations == 0U);
  const auto expected = ordinary.predict(graph.input());
  constexpr std::size_t injected_bytes = 1024U * 1024U;
  allocations = backend::detail::graph_transfer_ledger().allocations;
  backend::DeviceResidentInferenceOwner injected(
      graph.request(), prepared_execution(), std::nullopt, injected_bytes);
  // When: construction reserves N and two actual predictions call the same
  // prepared vendor methods, without changing their matmul arguments.
  const auto resources = injected.preparation_resources().matrix;
  REQUIRE(resources.required_workspace_bytes == injected_bytes);
  REQUIRE(resources.reserved_workspace_bytes == injected_bytes);
  REQUIRE(resources.workspace_address != nullptr);
  CHECK(resources.workspace_allocations == 1U);
  CHECK(backend::detail::graph_transfer_ledger().allocations - allocations ==
        ordinary_load_allocations + 1U);
  require_stable_prediction(injected, graph, expected);
  // Then: one actual allocation at load, no predict allocations, every prepared
  // execution receives the same pointer, and N=0 output bits are unchanged.
}

TEST_CASE("Should include injected workspace when the complete materialization "
          "peak determines admission") {
  // Given: both real guarded lifecycle peaks, not a weight-only one-byte limit.
  // This larger batch makes resident scratch dominate staging even without N.
  const backend::detail::DeviceContext device;
  require_fixture_device(device);
  PreparationGraph graph(64U, 3U, 5U, {7U, 11U}, 13U);
  constexpr std::size_t injected_bytes = 1024U * 1024U;
  backend::DeviceResidentInferenceOwner observed(
      graph.request(), prepared_execution(), std::nullopt, injected_bytes);
  const auto resources = observed.preparation_resources();
  CHECK(resources.known_host_bytes ==
        resources.known_host_bytes_without_workspace + injected_bytes);
  REQUIRE_MESSAGE(resources.known_host_bytes >
                      resources.known_host_bytes_without_workspace,
                  fixture_scope(device));
  const auto limit = resources.known_host_bytes_without_workspace +
                     (resources.known_host_bytes -
                      resources.known_host_bytes_without_workspace) /
                         2U;
  REQUIRE(limit > resources.known_host_bytes_without_workspace);
  REQUIRE(limit < resources.known_host_bytes);
  const auto allocations = backend::detail::graph_transfer_ledger().allocations;
  // When: the limit admits all no-workspace bytes but excludes the new peak.
  try {
    backend::DeviceResidentInferenceOwner refused(
        graph.request(), prepared_execution(),
        kamerton::hip::engine::capacity::MaterializationLimit{
            limit, "TEST_ONLY:between-complete-peaks"},
        injected_bytes);
    FAIL("workspace-inclusive peak must refuse");
  } catch (const kamerton::hip::engine::EngineError &error) {
    CHECK(error.code() ==
          kamerton::hip::engine::EngineErrorCode::allocation_failed);
  }
  CHECK(backend::detail::graph_transfer_ledger().allocations > allocations);
  backend::DeviceResidentInferenceOwner accepted(
      graph.request(), prepared_execution(),
      kamerton::hip::engine::capacity::MaterializationLimit{
          resources.known_host_bytes, "TEST_ONLY:complete-peak"},
      injected_bytes);
  // Then: the exact complete peak is accepted, including one reserved N buffer.
  CHECK(accepted.preparation_resources().known_host_bytes ==
        resources.known_host_bytes);
  CHECK(accepted.preparation_resources().matrix.workspace_allocations == 1U);
  CHECK(accepted.preparation_resources().matrix.reserved_workspace_bytes ==
        injected_bytes);
}

} // namespace
