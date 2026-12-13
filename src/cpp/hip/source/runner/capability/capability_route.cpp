#include "capability_route.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#ifdef KAMERTON_HAS_HIP_DEVICE
#include <cstdint>
#include <span>
#include <vector>

#include "../../backend/hip_device/hip_device_executor.hpp"
#include "kamerton/dtypes/tensor.hpp"
#endif

namespace kamerton::hip::runner::detail {
namespace {

using configuration::NumericDataType;

constexpr std::size_t fp32_denominator_index = 1U;

constexpr std::string_view device_target_explanation =
    "No executing HIP device exposed the requested device's "
    "hip_gcn_arch_name target identity, so the rocm_hip route can neither "
    "execute nor advertise a capability.";
constexpr std::string_view dtype_absent_explanation =
    "A proven negative type-presence observation excludes this compute dtype "
    "on the selected rocm_hip route; missing proof is not a negative.";

/** Denominator position of a compute dtype; ExecutionConfiguration admits no
 * fp64 compute dtype, so fp64 cannot reach a device-route refusal. */
[[nodiscard]] std::size_t denominator_index(NumericDataType dtype) {
  switch (dtype) {
  case NumericDataType::bf16:
    return 0U;
  case NumericDataType::fp32:
    return fp32_denominator_index;
  case NumericDataType::fp64:
  case NumericDataType::fp16:
    break;
  }
  throw std::logic_error("compute dtype is outside the capability denominator");
}

[[nodiscard]] CapabilityRefusal refusal_for(const CapabilityRegistration &row,
                                            std::string_view explanation) {
  return {
      .reason_code = std::string(row.unsupported_reason_code),
      .explanation = std::string(explanation),
      .capability_predicate_id = std::string(row.predicate_id),
  };
}

/** Only an admitted, executed and same-device witness resolves storage.
 * A bound mismatch is negative evidence; absence or foreign identity is
 * unknown. */
[[nodiscard]] contracts::CapabilityAnswer
bf16_storage_answer(const DeviceRouteObservation &observation) {
  const auto &answer = observation.bf16_known_answer;
  if (observation.admission.at(0U) != RouteAdmission::admitted ||
      !observation.device.has_value() || !answer.executed ||
      answer.numeric_route.empty() ||
      answer.runtime_architecture != observation.device->architecture ||
      answer.device_ordinal != observation.device->device_ordinal) {
    return contracts::CapabilityAnswer::not_claimed;
  }
  return contracts::capability_answer(std::ranges::equal(
      answer.observed_words, bf16_known_answer_expected_words));
}

#ifdef KAMERTON_HAS_HIP_DEVICE
[[nodiscard]] configuration::ExecutionConfiguration
with_dtype(const configuration::ExecutionConfiguration &execution,
           NumericDataType dtype) {
  return {
      execution.target(),
      configuration::ExecutionDataTypes{
          .master = execution.data_types().master,
          .compute = dtype,
          .accumulation = execution.data_types().accumulation,
          .storage = dtype,
      },
      execution.materialization_permission(),
  };
}

/** Each denominator dtype through the closed execution catalog and then the
 * ordinary route's own admission, both executed product checks. */
[[nodiscard]] std::array<RouteAdmission, 2U>
route_admissions(const configuration::ExecutionConfiguration &execution) {
  constexpr std::array dtypes{
      NumericDataType::bf16,
      NumericDataType::fp32,
  };
  std::array<RouteAdmission, 2U> admissions{};
  for (std::size_t index = 0U; index < dtypes.size(); ++index) {
    try {
      admissions.at(index) =
          backend::route_admits(with_dtype(execution, dtypes.at(index)))
              ? RouteAdmission::admitted
              : RouteAdmission::device_route_refused;
    } catch (const configuration::ConfigurationError &) {
      admissions.at(index) = RouteAdmission::execution_catalog_refused;
    }
  }
  return admissions;
}

[[nodiscard]] std::vector<dtypes::BFloat16>
decode_bf16_known_answer_words(std::span<const std::uint32_t> words) {
  std::vector<dtypes::BFloat16> values;
  values.reserve(words.size());
  for (const auto word : words) {
    values.push_back(
        dtypes::BFloat16::from_bits(static_cast<std::uint16_t>(word >> 16U)));
  }
  return values;
}

/** The BF16 probe executes hipBLASLt on exact small integers without imposing
 * reduction order. The native-matrix predicate remains independently
 * unqualified. */
[[nodiscard]] RouteKnownAnswer execute_bf16_known_answer(
    const configuration::ExecutionConfiguration &execution) {
  const auto left_values =
      decode_bf16_known_answer_words(bf16_known_answer_left_words);
  const auto right_values =
      decode_bf16_known_answer_words(bf16_known_answer_right_words);
  const auto left = dtypes::TensorView<dtypes::BFloat16>::contiguous(
      left_values, ::kamerton::configuration::TensorShape(
                       std::array<std::uint64_t, 2U>{2U, 3U}));
  const auto right = dtypes::TensorView<dtypes::BFloat16>::contiguous(
      right_values, ::kamerton::configuration::TensorShape(
                        std::array<std::uint64_t, 2U>{3U, 1U}));
  backend::HipDeviceExecutor executor;
  const auto product = executor.matrix_multiplication(left, right, execution);
  std::string reduction_route = product.route.reduction_route + ":" +
                                product.provider_solution.kernel_name;
  RouteKnownAnswer answer{
      .executed = true,
      .observed_words = {},
      .numeric_route = product.route.numeric_route,
      .reduction_route = std::move(reduction_route),
      .contraction_policy = product.route.contraction_policy,
      .runtime_architecture = product.route.runtime_architecture,
      .device_ordinal = static_cast<std::uint64_t>(executor.device_ordinal()),
  };
  for (const auto value : product.result.values()) {
    answer.observed_words.push_back(static_cast<std::uint32_t>(value.bits())
                                    << 16U);
  }
  return answer;
}

[[nodiscard]] std::uint64_t positive_or_zero(std::int64_t value) noexcept {
  return value > 0 ? static_cast<std::uint64_t>(value) : 0U;
}
#endif

} // namespace

CapabilityRefusalError::CapabilityRefusalError(CapabilityRefusal refusal)
    : std::runtime_error(refusal.explanation), refusal_(std::move(refusal)) {}

bool target_identity_observed(const DeviceRouteObservation &observation,
                              std::string_view requested_device) {
  if (!observation.device.has_value() || requested_device.empty()) {
    return false;
  }
  const std::string_view architecture = observation.device->architecture;
  if (observation.device->target_scheme != "hip_gcn_arch_name" ||
      requested_device == "host_cpu") {
    return false;
  }
  return backend::detail::hip_device_identity_matches(architecture,
                                                      requested_device);
}

std::array<DtypePredicates, 2U>
dtype_predicates(const DeviceRouteObservation &observation) {
  // BF16 presence and library acceleration come from the executed hipBLASLt
  // matrix known answer. FP32 is unimplemented on this route and stays
  // not_claimed.
  using contracts::CapabilityAnswer;
  std::array<DtypePredicates, 2U> predicates{};
  const auto bf16_answer = bf16_storage_answer(observation);
  const auto &bf16 = observation.bf16_known_answer;
  const bool bf16_present = bf16_answer == CapabilityAnswer::proven_true;
  predicates.at(0U) = {
      .type_present = bf16_answer,
      .library_accelerated =
          bf16_present && bf16.numeric_route.starts_with("hipblaslt_")
              ? CapabilityAnswer::proven_true
              : CapabilityAnswer::not_claimed,
      .native_matrix_core_on_this_device = CapabilityAnswer::not_claimed,
  };
  predicates.at(fp32_denominator_index) = {
      .type_present = CapabilityAnswer::not_claimed,
      .library_accelerated = CapabilityAnswer::not_claimed,
      .native_matrix_core_on_this_device = CapabilityAnswer::not_claimed,
  };
  return predicates;
}

std::optional<CapabilityRefusal>
device_route_refusal(const DeviceRouteObservation &observation,
                     const configuration::ExecutionConfiguration &execution) {
  if (!target_identity_observed(observation, execution.target().device_id)) {
    return refusal_for(capability_registration(bf16_provider_route_id, "",
                                               target_identity_observed_kind),
                       device_target_explanation);
  }
  const std::size_t index = denominator_index(execution.data_types().compute);
  if (dtype_predicates(observation).at(index).type_present ==
      contracts::CapabilityAnswer::proven_false) {
    return refusal_for(capability_registration(bf16_provider_route_id,
                                               dtype_denominator.at(index),
                                               type_present_kind),
                       dtype_absent_explanation);
  }
  return std::nullopt;
}

CapabilityRefusal device_target_identity_refusal() {
  return refusal_for(capability_registration(bf16_provider_route_id, "",
                                             target_identity_observed_kind),
                     device_target_explanation);
}

DeviceRouteObservation
observe_device_route(const configuration::ExecutionConfiguration &execution) {
  DeviceRouteObservation observation{
      .device = std::nullopt,
      .admission =
          {
              RouteAdmission::device_route_refused,
              RouteAdmission::device_route_refused,
          },
      .compiled_offload_architectures = {},
  };
#ifdef KAMERTON_HAS_HIP_DEVICE
  observation.compiled_offload_architectures =
      KAMERTON_HIP_OFFLOAD_ARCHITECTURES;
  observation.admission = route_admissions(execution);
  const auto query = backend::query_runtime_device();
  if (!query.available) {
    return observation;
  }
  observation.device = RuntimeDeviceObservation{
      .device_ordinal = static_cast<std::uint64_t>(query.device_ordinal),
      .device_name = query.device_name,
      .architecture = query.architecture,
      .compute_unit_count = positive_or_zero(query.compute_unit_count),
      .wave_width = positive_or_zero(query.warp_size),
      .shared_memory_per_block = query.shared_memory_per_block,
  };
  if (target_identity_observed(observation, execution.target().device_id) &&
      observation.admission[0U] == RouteAdmission::admitted) {
    observation.bf16_known_answer = execute_bf16_known_answer(execution);
  }
#else
  static_cast<void>(execution);
#endif
  return observation;
}

void require_device_route_capabilities(
    const configuration::ExecutionConfiguration &execution) {
  const auto observation = observe_device_route(execution);
  if (auto refusal = device_route_refusal(observation, execution)) {
    throw CapabilityRefusalError(std::move(*refusal));
  }
  // Missing proof is not a capability refusal; ordinary admission/execution
  // remains responsible for its own failure class.
}

} // namespace kamerton::hip::runner::detail
