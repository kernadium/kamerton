#include "../engine/runtime_capability.hpp"

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <cstdint>
#include <exception>
#include <string>

#include "device_storage/device_tensor_internal.hpp"
#include "kamerton/kokkos/backend/device_tensor.hpp"
#include "kamerton/kokkos/engine/error.hpp"

namespace {

// Derived exact binary32 probe: changing either operand requires changing the
// expected result while retaining an exactly representable non-identity add.
constexpr float probe_initial_value = 1.5F;
constexpr float probe_increment = 0.25F;
constexpr float probe_expected_value = 1.75F;

// Both exact initial midpoints are rounded by the same physical BF16 store
// helper as graph outputs. The even/odd cases round to 1 and 1.015625, then
// execute a nonidentity add and another BF16 store, yielding 1.25/1.265625.
constexpr std::array<std::uint16_t, 2U> bf16_expected_words{0x3fa0U, 0x3fa2U};
constexpr float bf16_initial_even = 0x1.01p0F;
constexpr float bf16_initial_odd = 0x1.03p0F;

} // namespace

namespace kamerton::kokkos::engine::detail {
namespace {

[[nodiscard]] DeviceStoreAddWitness store_add_witness(float initial,
                                                      std::uint32_t width,
                                                      std::uint32_t expected,
                                                      std::uint32_t observed) {
  return {
      .initial_binary32_bits = std::bit_cast<std::uint32_t>(initial),
      .increment_binary32_bits = std::bit_cast<std::uint32_t>(probe_increment),
      .stored_binary_width = width,
      .expected_stored_bits = expected,
      .observed_stored_bits = observed,
  };
}

std::array<std::uint16_t, 2U>
query_bfloat16(const backend::DeviceExecutionSpace &execution_space) {
  backend::DeviceBFloat16Storage const probe(
      Kokkos::view_alloc(execution_space, "kamerton_capability_bfloat16"),
      bf16_expected_words.size());
  using ProbeRange = Kokkos::RangePolicy<backend::DeviceExecutionSpace,
                                         Kokkos::IndexType<std::uint64_t>>;
  Kokkos::parallel_for(
      "kamerton_capability_bfloat16_store_add",
      ProbeRange(execution_space, 0U, bf16_expected_words.size()),
      KOKKOS_LAMBDA(const std::uint64_t index) {
        const float initial =
            index == 0U ? bf16_initial_even : bf16_initial_odd;
        probe(index) =
            backend::detail::stored_value<backend::DeviceBFloat16>(initial);
        const float operand = backend::detail::compute_value(probe(index));
        probe(index) = backend::detail::stored_value<backend::DeviceBFloat16>(
            operand + probe_increment);
      });
  backend::detail::require_successful_launch(
      "Kokkos BF16 capability-probe launch");
  execution_space.fence("Kamerton BF16 capability-probe completion");
  const auto observed =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, probe);
  return {
      std::bit_cast<std::uint16_t>(observed(0U)),
      std::bit_cast<std::uint16_t>(observed(1U)),
  };
}

} // namespace

RuntimeCapabilityObservation query_runtime_capability() {
  if (!Kokkos::is_initialized()) {
    throw EngineError(
        EngineErrorCode::unsupported_execution_profile,
        "capability query requires one initialized Kokkos context");
  }
  try {
    const backend::DeviceExecutionSpace execution_space;
    // runtime_query: one execution-space instance selects the allocation,
    // launch, completion, and exact device-properties index.
    backend::DeviceFloatStorage const probe(
        Kokkos::view_alloc(execution_space, "kamerton_capability_binary32"),
        1U);
    Kokkos::deep_copy(execution_space, probe, probe_initial_value);
    using ProbeRange = Kokkos::RangePolicy<backend::DeviceExecutionSpace,
                                           Kokkos::IndexType<std::uint64_t>>;
    Kokkos::parallel_for(
        "kamerton_capability_binary32_add", ProbeRange(execution_space, 0U, 1U),
        KOKKOS_LAMBDA(const std::uint64_t element_index) {
          probe(element_index) = probe(element_index) + probe_increment;
        });
    backend::detail::require_successful_launch(
        "Kokkos binary32 capability-probe launch");
    execution_space.fence("Kamerton binary32 capability-probe completion");
    float observed = 0.0F;
    Kokkos::deep_copy(observed, Kokkos::subview(probe, 0U));
    const auto bf16_words = query_bfloat16(execution_space);
    const int device_ordinal =
        backend::detail::execution_device_ordinal(execution_space);
    const auto properties =
        backend::detail::runtime_device_properties(device_ordinal);
    const auto versions = backend::detail::runtime_versions();
    return RuntimeCapabilityObservation{
        .runtime_architecture = properties.architecture,
        .device_name = properties.device_name,
        .device_ordinal = device_ordinal,
        .hip_runtime_version = versions.hip_runtime,
        .hip_driver_version = versions.hip_driver,
        .kokkos_version = KOKKOS_VERSION,
        .compute_unit_count = properties.compute_unit_count,
        .wave_width = properties.wave_width,
        .shared_memory_per_block = properties.shared_memory_per_block,
        .binary32_store_add = store_add_witness(
            probe_initial_value, 32U,
            std::bit_cast<std::uint32_t>(probe_expected_value),
            std::bit_cast<std::uint32_t>(observed)),
        .bfloat16_store_add =
            {
                {
                    store_add_witness(bf16_initial_even, 16U,
                                      bf16_expected_words[0U], bf16_words[0U]),
                    store_add_witness(bf16_initial_odd, 16U,
                                      bf16_expected_words[1U], bf16_words[1U]),
                },
            },
        .openmp_concurrency = properties.openmp_concurrency,
    };
  } catch (const backend::DeviceError &error) {
    throw EngineError(EngineErrorCode::runtime_failure, error.what());
  } catch (const std::exception &error) {
    throw EngineError(EngineErrorCode::runtime_failure, error.what());
  }
}

} // namespace kamerton::kokkos::engine::detail
