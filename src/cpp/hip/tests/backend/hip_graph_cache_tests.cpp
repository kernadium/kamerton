#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../source/backend/hip_device/hip_device_executor.hpp"
#include "hip_device_test_support.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/contracts/element_data_type.hpp"
#include "kamerton/dtypes/tensor.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace {
namespace backend = kamerton::hip::backend;
namespace support = backend::test_support;
namespace configuration = kamerton::configuration;
namespace pack = kamerton::tensorpack;
namespace data = kamerton::dtypes;

void exercise_cache(const configuration::ExecutionConfiguration &execution) {
  // Given: a zero-output BF16 graph with loss one, whose genuine retained
  // stores are exported before the original one-use reverse consumes its owner.
  const support::OverflowScalarBlockFixture scalar_block;
  const auto matrix = scalar_block.one_matrix();
  const auto scale = scalar_block.one_scale();
  const std::array blocks{support::uniform_residual_block(scale, matrix)};
  const auto record = [&](float value) {
    return pack::tensor_record(
        "output", data::OwnedTensor<data::BFloat16>(
                      std::vector<data::BFloat16>{
                          data::BFloat16::from_bits(static_cast<std::uint16_t>(
                              std::bit_cast<std::uint32_t>(value) >> 16U))},
                      matrix.descriptor().shape()));
  };
  for (const bool biased : {false, true}) {
    CAPTURE(biased);
    const backend::DeviceGraphLossForwardRequest request{
        .graph = {.graph = {.graph = {.input = scalar_block.zero_matrix(),
                                      .input_projection_weight = matrix,
                                      .blocks = blocks,
                                      .rms_epsilon = 1.0},
                            .final_normalization_scale = scale},
                  .output_projection_weight = matrix,
                  .output_projection_bias =
                      biased ? std::optional(scalar_block.zero_vector())
                             : std::nullopt},
        .loss_identity = configuration::LossIdentity::mean_squared_error,
        .target = matrix};
    backend::HipDeviceExecutor executor;
    auto original = executor.graph_loss_forward(request, execution);
    REQUIRE(original.loss().values().front() == 1.0F);
    const pack::TensorPack cache(executor.dump_graph_cache(original));
    // Explicit publication reads live compute buffers, never FP32 masters.
    const pack::TensorPack complete(executor.dump_graph_cache(original, true));
    CHECK(complete.records().size() ==
          cache.records().size() + 7U + static_cast<std::size_t>(biased));
    std::size_t parameters = 0U;
    for (const auto &store : complete.records()) {
      if (!store.name().starts_with("parameters.")) {
        continue;
      }
      ++parameters;
      CHECK(cache.find(store.name()) == nullptr);
      CHECK(store.element_data_type() == data::ElementDataType::bfloat16);
      std::size_t offset = 0U;
      const auto word =
          pack::serialization::read_unsigned(store.payload(), offset, 2U);
      CHECK(
          word ==
          (store.name() == "parameters.output_projection.bias" ? 0U : 0x3F80U));
    }
    CHECK(parameters == 7U + static_cast<std::size_t>(biased));
    for (const auto &store : cache.records()) {
      const bool statistic = store.name().ends_with("mean_square");
      CHECK(store.element_data_type() ==
            (!statistic ? data::ElementDataType::bfloat16
                        : data::ElementDataType::binary32));
    }
    static_cast<void>(executor.graph_loss_backward(original, execution));
    std::vector<pack::TensorRecord> altered(cache.records().begin(),
                                            cache.records().end());
    const auto output = std::ranges::find(altered, std::string("output"),
                                          &pack::TensorRecord::name);
    REQUIRE(output != altered.end());
    *output = record(1.0F);
    const pack::TensorPack changed(std::move(altered));
    // When: loss runs over the imported output rather than recomputing the
    // zero-output graph. The changed store is a control, not a valid producer
    // report or a bypass of ordinary authenticated artifact admission.
    auto resumed = executor.graph_loss_forward(request, execution, nullptr,
                                               nullptr, &changed);
    // Then: exact zero loss/gradients discriminate a hidden forward replay.
    CHECK(resumed.loss().values().front() == 0.0F);
    const auto gradients = executor.graph_loss_backward(resumed, execution);
    CHECK(gradients.input_gradient.values().front() == 0.0F);
    CHECK(gradients.output_projection_weight_gradient.values().front() == 0.0F);
    for (const bool missing : {false, true}) {
      const std::string_view case_id =
          missing ? "missing_output" : "nonfinite_output";
      INFO(case_id);
      std::vector<pack::TensorRecord> invalid(cache.records().begin(),
                                              cache.records().end());
      const auto found = std::ranges::find(invalid, std::string("output"),
                                           &pack::TensorRecord::name);
      REQUIRE(found != invalid.end());
      if (missing) {
        invalid.erase(found);
      } else {
        *found = record(std::numeric_limits<float>::infinity());
      }
      const pack::TensorPack refused(std::move(invalid));
      CHECK_THROWS(static_cast<void>(executor.graph_loss_forward(
          request, execution, nullptr, nullptr, &refused)));
      auto retry = executor.graph_loss_forward(request, execution, nullptr,
                                               nullptr, &cache);
      CHECK(retry.loss().values().front() == 1.0F);
      static_cast<void>(executor.graph_loss_backward(retry, execution));
    }
  }
}

TEST_CASE("Should consume retained native stores without replay when the BF16 "
          "compute mode restores a graph cache") {
  // Given: the admitted BF16 compute profile selects the graph/cache owner.
  // When: the codec exercises BF16 activations and FP32 statistics.
  exercise_cache(support::bf16_device_execution());
  // Then: the assertions discriminate replay and altered dtypes.
}

TEST_CASE("Should store BF16 affine output once when bias moves a dot product "
          "across a midpoint") {
  // Given: a one-wide graph retaining normalized=181/256. Multiplication by
  // 129/128 and bias=1/512 distinguishes one final store from a pre-bias store.
  const std::array<float, 1U> one{1.0F}, zero{0.0F}, weight{1.0078125F},
      bias{0.001953125F};
  const auto matrix = [](const auto &values) {
    return support::contiguous(values, std::array<std::uint64_t, 2U>{1U, 1U});
  };
  const auto scale =
      support::contiguous(one, std::array<std::uint64_t, 1U>{1U});
  const std::array blocks{backend::DeviceResidualBlockParameters{
      .normalization_scale = scale,
      .up_projection_weight = matrix(zero),
      .gate_projection_weight = matrix(zero),
      .down_projection_weight = matrix(zero)}};
  const backend::DeviceOutputProjectedResidualGraphForwardRequest request{
      .graph = {.graph = {.input = matrix(one),
                          .input_projection_weight = matrix(one),
                          .blocks = blocks,
                          .rms_epsilon = 1.0},
                .final_normalization_scale = scale},
      .output_projection_weight = matrix(weight),
      .output_projection_bias =
          support::contiguous(bias, std::array<std::uint64_t, 1U>{1U})};
  const auto execution = support::device_execution(
      "hipblaslt", configuration::NumericDataType::bf16);
  backend::HipDeviceExecutor executor;
  // When: both existing graph owners execute the same BF16 compound affine.
  auto retained = executor.staged_graph_forward(request, execution);
  const auto output_only =
      executor.graph_output(request, std::nullopt, execution);
  // Then: single-store gives 183/256, while premature narrowing gives 182/256.
  CHECK(retained.output().values().front() == 0.71484375F);
  CHECK(output_only.output.values().front() == 0.71484375F);

  // The same BF16 graph also retains non-BF16-exact RMS statistics. Neither
  // a narrowed record nor BF16 rounding hidden inside an FP32 buffer passes.
  const std::array<float, 1U> off_grid_residual{1.0078125F};
  auto statistics_request = request;
  statistics_request.graph.graph.input = matrix(off_grid_residual);
  auto statistics =
      executor.staged_graph_forward(statistics_request, execution);
  const pack::TensorPack cache(executor.dump_graph_cache(statistics));
  for (const auto name : {"final_normalization.mean_square",
                          "final_normalization.inverse_root_mean_square"}) {
    INFO(name);
    const auto *record = cache.find(name);
    REQUIRE(record != nullptr);
    CHECK(record->element_data_type() == data::ElementDataType::binary32);
    REQUIRE(record->payload().size() == sizeof(float));
    std::size_t offset = 0U;
    const auto word = pack::serialization::read_unsigned(record->payload(),
                                                         offset, sizeof(float));
    CHECK((word & 0xffffU) != 0U);
  }
}

} // namespace
