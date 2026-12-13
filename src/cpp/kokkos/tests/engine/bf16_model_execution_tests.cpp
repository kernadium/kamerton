#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <string>
#include <variant>
#include <vector>

#include "../../../test/current_configuration_test_support.hpp"
#include "../../source/backend/device_storage/device_tensor_internal.hpp"
#include "engine_test_support.hpp"
#include "kamerton/kokkos/backend/device_product_workspace.hpp"
#include "kamerton/kokkos/backend/rms_norm_forward.hpp"
#include "kamerton/kokkos/engine/activation_cache.hpp"
#include "kamerton/kokkos/engine/engine.hpp"
#include "kamerton/kokkos/engine/error.hpp"
#include "kamerton/kokkos/engine/gradient_state.hpp"
#include "kamerton/kokkos/engine/state.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "kokkos_device_test_support.hpp"

namespace backend = kamerton::kokkos::backend;
namespace configuration = kamerton::kokkos::configuration;
namespace contracts = kamerton::contracts;
namespace engine = kamerton::kokkos::engine;
namespace engine_support = kamerton::kokkos::engine::test_support;
namespace tensorpack = kamerton::kokkos::tensorpack;
namespace support = backend::test_support;
namespace input_support = kamerton::configuration::test_support;

namespace {

configuration::AdmittedConfiguration bf16_configuration() {
  return input_support::graph_configuration(
      engine_support::unit_model(), 1,
      configuration::LossIdentity::mean_squared_error,
      configuration::NumericDataType::bf16);
}

engine::InitializedEngine scalar_engine() {
  const auto configuration = bf16_configuration();
  const auto source =
      engine::initialize(configuration, input_support::initialization(0U));
  const auto dump = engine::dump_state(source);
  const auto pack = engine_support::read_pack_from_dump(dump);
  std::vector<tensorpack::TensorRecord> records;
  for (const auto &record : pack.records()) {
    // The head weight is zero, so the exact output is its rounded bias. The
    // other nonzero operands retain a real norm/block graph in the cache.
    const float value = record.name() == "output_projection.bias" ? 0x1.01p0F
                        : record.name() == "input_projection.weight" ||
                                record.name().ends_with("normalization_scale")
                            ? 1.0F
                            : 0.0F;
    records.emplace_back(record.name(), contracts::ElementDataType::binary32,
                         std::vector<std::uint64_t>(record.shape().begin(),
                                                    record.shape().end()),
                         engine_support::binary32_payload(value));
  }
  const auto bytes = engine_support::encode_pack(records);
  return engine::load_parameters(configuration, bytes,
                                 tensorpack::hash_tensor_pack(bytes));
}

TEST_CASE("Should restore actual BF16 graph storage when an authenticated "
          "cache is adopted") {
  // Given: FP32 masters include an exact BF16 midpoint in the output bias.
  auto direct = scalar_engine();
  const auto input = support::upload(std::array{0.75F}, "bf16_graph.input");
  const auto target = support::upload(std::array{0x1p-8F}, "bf16_graph.target");
  const auto input_view = support::matrix_view(input, 1U, 1U);
  const auto target_view =
      engine::GraphTarget(support::matrix_view(target, 1U, 1U));
  const auto forward = engine::forward(direct, input_view, "bf16.cache.0");
  CHECK(engine_support::scalar_bf16_value(forward.output()) == 0x3f80U);
  const auto records = engine::dump_activation_cache(direct, forward);
  for (const auto &record : records) {
    const bool statistic = record.name().ends_with(".mean_square") ||
                           record.name().ends_with(".inverse_root_mean_square");
    CHECK(record.element_data_type() ==
          (statistic ? contracts::ElementDataType::binary32
                     : contracts::ElementDataType::bfloat16));
  }
  const auto cache =
      engine_support::read_encoded_pack(records, engine_support::broad_budget);
  auto restored = scalar_engine();
  const auto loaded = engine::load_activation_cache(
      restored, cache, restored.parameter_generation_identity(),
      "bf16.cache.0");
  CHECK(engine_support::scalar_bf16_value(loaded.output()) == 0x3f80U);

  // When: direct and restored authorities each perform their single reverse.
  const auto reverse =
      engine::backward(direct, forward, target_view, "bf16.cache.0");
  const auto restored_reverse =
      engine::backward(restored, loaded, target_view, "bf16.cache.0");

  // Then: losses and all FP32 parameter gradients agree bit-for-bit, while
  // the public input-gradient storage is actually uint16 BF16.
  CHECK(engine_support::scalar_fp32_value(reverse.loss()) == 0x1.fc02p-1F);
  CHECK(std::bit_cast<std::uint32_t>(
            engine_support::scalar_fp32_value(reverse.loss())) ==
        std::bit_cast<std::uint32_t>(
            engine_support::scalar_fp32_value(restored_reverse.loss())));
  CHECK(engine_support::scalar_bf16_value(reverse.input_gradient()) == 0x0000U);
  CHECK(engine_support::scalar_bf16_value(restored_reverse.input_gradient()) ==
        0x0000U);
  const auto *bias = reverse.gradient_registry().find("output_projection.bias");
  REQUIRE(bias != nullptr);
  CHECK(engine_support::scalar_fp32_value(bias->view()) == 0x1.fep0F);
  const auto direct_gradients =
      engine::dump_gradients(reverse.gradient_registry());
  const auto restored_gradients =
      engine::dump_gradients(restored_reverse.gradient_registry());
  CHECK(std::ranges::equal(direct_gradients, restored_gradients));
}

TEST_CASE("Should refuse before adoption when BF16 compute parameters differ") {
  // Given: a finite cache parameter differs from its authenticated FP32 master.
  auto source = scalar_engine();
  const auto input = support::upload(std::array{0.75F}, "bf16_refusal.input");
  const auto input_view = support::matrix_view(input, 1U, 1U);
  const auto forward = engine::forward(source, input_view, "bf16.refusal.0");
  auto records = engine::dump_activation_cache(source, forward);
  auto found = std::ranges::find(
      records, std::string{"parameters.output_projection.bias"},
      &tensorpack::TensorRecord::name);
  REQUIRE(found != records.end());
  *found = tensorpack::TensorRecord(found->name(),
                                    contracts::ElementDataType::bfloat16, {1U},
                                    {std::byte{0x81}, std::byte{0x3f}});
  const auto cache =
      engine_support::read_encoded_pack(records, engine_support::broad_budget);
  auto target = scalar_engine();
  // When: admission compares the actual cached bits to authenticated masters.
  engine_support::require_engine_error(
      [&] {
        static_cast<void>(engine::load_activation_cache(
            target, cache, target.parameter_generation_identity(),
            "bf16.refusal.0"));
      },
      engine::EngineErrorCode::parameter_fingerprint_mismatch,
      "mismatching BF16 compute parameter was accepted");
  // Then: refusal has not adopted an authority and a fresh forward still works.
  CHECK(engine_support::scalar_bf16_value(
            engine::forward(target, input_view, "bf16.retry.0").output()) ==
        0x3f80U);
}

struct RecordedFenceObserver final {
  static inline std::vector<std::string> *recorded = nullptr;

  static void wait(const backend::DeviceExecutionSpace &space,
                   const char *label,
                   backend::detail::DirectExecutionSpaceFence direct_fence) {
    if (recorded != nullptr && label != nullptr) {
      recorded->emplace_back(label);
    }
    direct_fence(space, label);
  }

  explicit RecordedFenceObserver(std::vector<std::string> &target)
      : previous_(backend::detail::execution_space_fence_wait_slot().exchange(
            &wait, std::memory_order_acq_rel)) {
    recorded = &target;
  }

  ~RecordedFenceObserver() noexcept {
    backend::detail::execution_space_fence_wait_slot().store(
        previous_, std::memory_order_release);
    recorded = nullptr;
  }

  RecordedFenceObserver(const RecordedFenceObserver &) = delete;
  RecordedFenceObserver &operator=(const RecordedFenceObserver &) = delete;

private:
  backend::detail::ExecutionSpaceFenceWait previous_ = nullptr;
};

TEST_CASE("Should fence once per deferred graph phase when BF16 forward and "
          "backward execute") {
  // Given: a two-block BF16 model and an execution-space fence observer.
  const auto model =
      configuration::ModelConfiguration(2, 2, 2, 2, 2, true, 1.0e-6);
  const auto cfg = input_support::graph_configuration(
      model, 2, configuration::LossIdentity::mean_squared_error,
      configuration::NumericDataType::bf16);
  auto initialized = engine::initialize(cfg, input_support::initialization(3U));
  const auto input = support::upload(std::array{0.25F, -0.5F, 0.75F, -0.25F},
                                     "bf16_deferred.input");
  const auto target = support::upload(std::array{0.5F, 0.25F, -0.5F, 0.75F},
                                      "bf16_deferred.target");
  const auto input_view = support::matrix_view(input, 2U, 2U);
  const auto target_view =
      engine::GraphTarget(support::matrix_view(target, 2U, 2U));

  // When: BF16 forward and backward execute through deferred status phases.
  std::vector<std::string> forward_fences;
  engine::GraphForwardResult forward_result = [&] {
    const RecordedFenceObserver observer(forward_fences);
    return engine::forward(initialized, input_view, "bf16.deferred.0");
  }();
  std::vector<std::string> backward_fences;
  const engine::GraphBackwardResult backward_result = [&] {
    const RecordedFenceObserver observer(backward_fences);
    return engine::backward(initialized, forward_result, target_view,
                            "bf16.deferred.0");
  }();

  // Then: forward completes with one boundary fence, backward defers all
  // reverse graph work to one boundary fence after loss preflight, and no
  // deferred phase remains active on return.
  CHECK(backend::detail::ScopedDeferredStatusPhase::active() == nullptr);
  REQUIRE(forward_fences.size() == 1U);
  CHECK(forward_fences.front() == "Kamerton ordinary dense-forward completion");
  REQUIRE(!backward_fences.empty());
  CHECK(backward_fences.back() ==
        "Kamerton ordinary graph-backward completion");
  CHECK(std::ranges::count(backward_fences,
                           "Kamerton ordinary graph-backward completion") == 1);
  CHECK(std::ranges::count(backward_fences,
                           "Kamerton ordinary RMSNorm-backward completion") ==
        0);
  CHECK(std::ranges::count(backward_fences,
                           "Kamerton ordinary SwiGLU-backward completion") ==
        0);
  CHECK(
      std::isfinite(engine_support::scalar_fp32_value(backward_result.loss())));
}

TEST_CASE("Should refuse at the deferred phase boundary when a non-finite "
          "input enters BF16 forward") {
  // Given: a BF16 engine and an input containing a quiet NaN.
  auto initialized = scalar_engine();
  const auto bad_input =
      support::upload(std::array{std::numeric_limits<float>::quiet_NaN()},
                      "bf16_deferred.bad_input");
  const auto good_input =
      support::upload(std::array{0.75F}, "bf16_deferred.good_input");

  // When: forward executes over the deferred status phase with NaN input.
  support::require_error(
      [&] {
        static_cast<void>(engine::forward(
            initialized, support::matrix_view(bad_input, 1U, 1U),
            "bf16.deferred.bad"));
      },
      backend::DeviceErrorCode::non_finite);

  // Then: no deferred phase leaks and no stale authority blocks a clean retry.
  CHECK(backend::detail::ScopedDeferredStatusPhase::active() == nullptr);
  const auto retry =
      engine::forward(initialized, support::matrix_view(good_input, 1U, 1U),
                      "bf16.deferred.good");
  CHECK(engine_support::scalar_bf16_value(retry.output()) == 0x3f80U);
}

TEST_CASE("Should reuse session workspace buffers without reading poisoned "
          "bytes when repeated steps execute") {
  // Given: a session workspace whose pooled BF16 allocation is filled with NaN
  // before release, plus a two-block BF16 engine for repeated forward/backward
  // steps.
  backend::DeviceProductWorkspace workspace(
      {.left_elements = 4U, .right_elements = 4U, .product_elements = 4U});
  const backend::DeviceBFloat16 *poisoned_ptr = nullptr;
  {
    backend::detail::ScopedSessionStoragePool pool(workspace);
    const auto scratch = pool.acquire_bf16(4U, "bf16_pool.poison_probe");
    poisoned_ptr = scratch.data();
    Kokkos::deep_copy(scratch, static_cast<backend::DeviceBFloat16>(
                                   std::numeric_limits<float>::quiet_NaN()));
  }
  const auto bf16_input = support::upload(
      std::array{backend::DeviceBFloat16(0.5F), backend::DeviceBFloat16(-0.5F),
                 backend::DeviceBFloat16(1.0F), backend::DeviceBFloat16(-1.0F)},
      "bf16_pool.rms_input");
  const auto bf16_scale = support::upload(
      std::array{backend::DeviceBFloat16(1.0F), backend::DeviceBFloat16(1.0F)},
      "bf16_pool.rms_scale");
  const auto rms_view = support::matrix_view(bf16_input, 2U, 2U);
  const auto scale_view = support::vector_view(bf16_scale, 2U);

  // When: RMSNorm executes inside the same session pool while holding a first
  // result and launching a second simultaneously live result, and two
  // consecutive engine forward/backward steps run on the same engine.
  {
    const backend::detail::ScopedSessionStoragePool pool(workspace);
    const auto first =
        backend::device_rms_norm_forward(rms_view, scale_view, 1.0e-6);
    const auto second =
        backend::device_rms_norm_forward(rms_view, scale_view, 1.0e-6);
    CHECK(first.normalized().data() == poisoned_ptr);
    CHECK(second.normalized().data() != first.normalized().data());
    const auto first_host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), first.normalized());
    const auto second_host = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), second.normalized());
    for (std::size_t idx = 0U; idx < 4U; ++idx) {
      CHECK(std::isfinite(static_cast<float>(first_host(idx))));
      CHECK(std::bit_cast<std::uint16_t>(first_host(idx)) ==
            std::bit_cast<std::uint16_t>(second_host(idx)));
    }
  }
  const auto model =
      configuration::ModelConfiguration(2, 2, 2, 2, 2, true, 1.0e-6);
  const auto cfg = input_support::graph_configuration(
      model, 2, configuration::LossIdentity::mean_squared_error,
      configuration::NumericDataType::bf16);
  auto initialized = engine::initialize(cfg, input_support::initialization(5U));
  const auto input = support::upload(std::array{0.25F, -0.5F, 0.75F, -0.25F},
                                     "bf16_pool.graph_input");
  const auto target = support::upload(std::array{0.5F, 0.25F, -0.5F, 0.75F},
                                      "bf16_pool.graph_target");
  const auto input_view = support::matrix_view(input, 2U, 2U);
  const auto target_view =
      engine::GraphTarget(support::matrix_view(target, 2U, 2U));
  float first_loss = 0.0F;
  const void *first_input_grad_ptr = nullptr;
  {
    const auto fwd = engine::forward(initialized, input_view, "bf16.pool.0");
    const auto bwd =
        engine::backward(initialized, fwd, target_view, "bf16.pool.0");
    first_loss = engine_support::scalar_fp32_value(bwd.loss());
    first_input_grad_ptr =
        std::get<backend::DeviceBFloat16TensorView>(bwd.input_gradient())
            .storage()
            .data();
  }
  const auto fwd2 = engine::forward(initialized, input_view, "bf16.pool.1");
  const auto bwd2 =
      engine::backward(initialized, fwd2, target_view, "bf16.pool.1");

  // Then: the second step reuses pooled storage and produces bit-identical loss
  // with no leaked session pool state.
  CHECK(backend::detail::ScopedSessionStoragePool::active() == nullptr);
  CHECK(std::get<backend::DeviceBFloat16TensorView>(bwd2.input_gradient())
            .storage()
            .data() == first_input_grad_ptr);
  CHECK(std::bit_cast<std::uint32_t>(engine_support::scalar_fp32_value(
            bwd2.loss())) == std::bit_cast<std::uint32_t>(first_loss));
}
} // namespace
