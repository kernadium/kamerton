#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../../../source/runner/capability/capability_route.hpp"
#include "../../../source/runner/runner_internal.hpp"
#include "../graph_process_test_support.hpp"
#include "../report_surgery.hpp"
#include "../runner_test_support.hpp"
#include "kamerton/hip/runner/application.hpp"
#include "kamerton/hip/runner/dispatch.hpp"
#include "kamerton/hip/runner/publication.hpp"

/** Capability-verb fixtures: requests, injected device observations, JSON
 * surgery for reader negatives, and observation recovery from evidence. */
namespace kamerton::hip::runner::capability_test_support {

namespace detail = runner::detail;
using detail::JsonObject;
using detail::JsonValue;

[[nodiscard]] inline ::kamerton::contracts::protocol::RunnerRequest
device_capabilities_request() {
  return ::kamerton::contracts::protocol::parse_request(
      test_support::bytes(test_support::request_json(
          "capabilities", false, false, "{}",
          graph_process_test_support::device_execution())));
}

[[nodiscard]] inline ::kamerton::contracts::protocol::RunnerRequest
default_capabilities_request() {
  return test_support::valid_request("capabilities");
}

[[nodiscard]] inline configuration::ExecutionConfiguration
execution_of(const ::kamerton::contracts::protocol::RunnerRequest &request) {
  return dispatch(request).execution();
}

/** The canonical process invocation of every capability fixture. */
[[nodiscard]] inline std::vector<std::string> canonical_argv() {
  return {"kamerton-engine-cpp_hip",
          "capabilities",
          "--request",
          "request.json",
          "--report",
          "outputs/report.json"};
}

[[nodiscard]] inline detail::CapabilityPublication publication() {
  return {.producer_identity_sha256 = std::string(63U, '0') + "7",
          .producer_argv = canonical_argv()};
}

/** An injected observation whose every predicate holds: the BF16 known answer
 * executed on the observed device and reproduced every word. */
[[nodiscard]] inline detail::DeviceRouteObservation
observation(std::string_view architecture = "gfx1151") {
  detail::RouteKnownAnswer answer{
      .executed = true,
      .observed_words = {detail::bf16_known_answer_expected_words.begin(),
                         detail::bf16_known_answer_expected_words.end()},
      .numeric_route =
          "hipblaslt_bf16_matrix_multiplication_fp32_compute_bf16_store",
      .reduction_route = "actual_per_product_vendor_matrix_reduction",
      .contraction_policy = KAMERTON_FP_CONTRACT,
      .runtime_architecture = std::string(architecture),
      .device_ordinal = 0U};
  return {.device =
              detail::RuntimeDeviceObservation{
                  .device_ordinal = 0U,
                  .device_name = "injected device",
                  .architecture = std::string(architecture),
                  .compute_unit_count = 40U,
                  .wave_width = 32U,
                  .shared_memory_per_block = 65536U},
          .admission = {detail::RouteAdmission::admitted,
                        detail::RouteAdmission::device_route_refused},
          .compiled_offload_architectures = "gfx1151",
          .bf16_known_answer = std::move(answer)};
}

using report_surgery::edited;
using report_surgery::element;
using report_surgery::member;

/** The predicate row with one identity inside a capabilities report. */
[[nodiscard]] inline JsonValue &predicate_row(JsonValue &report,
                                              std::string_view identity) {
  auto &rows = std::get<JsonValue::Array>(
      member(member(report, "capabilities"), "predicate_rows").storage);
  const auto found = std::ranges::find_if(rows, [&](const JsonValue &row) {
    return std::get<std::string>(member(row, "predicate_id").storage) ==
           identity;
  });
  if (found == rows.end()) {
    throw std::runtime_error("fixture predicate row is absent");
  }
  return *found;
}

[[nodiscard]] inline kamerton::contracts::CapabilityAnswer
predicate_value(const JsonValue &report, std::string_view identity) {
  for (const auto &row : std::get<JsonValue::Array>(
           member(member(report, "capabilities"), "predicate_rows").storage)) {
    if (std::get<std::string>(member(row, "predicate_id").storage) ==
        identity) {
      return detail::require_dtype_capability_answer(
          member(row, "predicate_value"));
    }
  }
  throw std::runtime_error("fixture predicate row is absent");
}

[[nodiscard]] inline std::uint32_t word_of(const JsonValue &value) {
  return static_cast<std::uint32_t>(
      std::stoul(std::get<std::string>(value.storage), nullptr, 16));
}

[[nodiscard]] inline std::uint64_t decimal_of(const JsonValue &value) {
  return std::stoull(std::get<std::string>(value.storage));
}

[[nodiscard]] inline detail::RouteAdmission
admission_of(const JsonValue &value) {
  const auto &text = std::get<std::string>(value.storage);
  if (text == "admitted") {
    return detail::RouteAdmission::admitted;
  }
  return text == "execution_catalog_refused"
             ? detail::RouteAdmission::execution_catalog_refused
             : detail::RouteAdmission::device_route_refused;
}

/** The observation a published evidence artifact records: recomposing it
 * with the same producer binding must reproduce the artifact exactly. */
[[nodiscard]] inline detail::DeviceRouteObservation
recorded_observation(const JsonValue &evidence) {
  const auto &device = member(evidence, "runtime_device");
  detail::DeviceRouteObservation recorded{
      .device =
          detail::RuntimeDeviceObservation{
              .device_ordinal = decimal_of(member(device, "device_ordinal")),
              .device_name =
                  std::get<std::string>(member(device, "device_name").storage),
              .architecture = std::get<std::string>(
                  member(device, "gcn_arch_name").storage),
              .compute_unit_count = 0U,
              .wave_width = 0U,
              .shared_memory_per_block = 0U},
      .admission = {},
      .compiled_offload_architectures = std::get<std::string>(
          member(member(evidence, "compiled_route"), "offload_architectures")
              .storage),
      .bf16_known_answer = {}};
  const auto &fields = std::get<detail::JsonObject>(evidence.storage).names;
  if (std::ranges::find(fields, "resident_forward_sequence") != fields.end()) {
    recorded.resident_forward_sequence = detail::canonicalize_protocol_json(
        member(evidence, "resident_forward_sequence"));
  }
  const auto &queries =
      std::get<JsonValue::Array>(member(evidence, "topology_queries").storage);
  for (const auto &query : queries) {
    const auto &fact = std::get<std::string>(member(query, "fact_id").storage);
    const auto &state =
        std::get<std::string>(member(query, "query_result").storage);
    const std::uint64_t value =
        state == "reported" ? decimal_of(member(query, "value")) : 0U;
    if (fact == "compute_unit_count") {
      recorded.device->compute_unit_count = value;
    } else if (fact == "wave_width") {
      recorded.device->wave_width = value;
    } else if (fact == "shared_memory_size") {
      recorded.device->shared_memory_per_block = value;
    }
  }
  const auto &probes = std::get<JsonValue::Array>(
      member(evidence, "dtype_route_probes").storage);
  for (std::size_t index = 0U; index < probes.size(); ++index) {
    recorded.admission.at(index) =
        admission_of(member(probes[index], "route_admission"));
  }
  const auto &answer = member(probes.front(), "known_answer");
  if (!detail::is_null(answer)) {
    recorded.bf16_known_answer.executed = true;
    for (const auto &word :
         std::get<JsonValue::Array>(member(answer, "observed_words").storage)) {
      recorded.bf16_known_answer.observed_words.push_back(word_of(word));
    }
    for (const auto &[field, target] :
         std::array<std::pair<std::string_view, std::string *>, 4U>{
             {{"numeric_route", &recorded.bf16_known_answer.numeric_route},
              {"reduction_route", &recorded.bf16_known_answer.reduction_route},
              {"contraction_policy",
               &recorded.bf16_known_answer.contraction_policy},
              {"runtime_architecture",
               &recorded.bf16_known_answer.runtime_architecture}}}) {
      *target = std::get<std::string>(member(answer, field).storage);
    }
    recorded.bf16_known_answer.device_ordinal =
        decimal_of(member(answer, "device_ordinal"));
  }
  return recorded;
}

/** The producer binding a published capabilities report names. */
[[nodiscard]] inline detail::CapabilityPublication
recorded_publication(const JsonValue &report, const JsonValue &evidence) {
  detail::CapabilityPublication recorded{
      .producer_identity_sha256 = std::get<std::string>(
          member(evidence, "producer_identity_sha256").storage),
      .producer_argv = {}};
  const auto &rows = std::get<JsonValue::Array>(
      member(member(report, "capabilities"), "predicate_rows").storage);
  const auto target = std::ranges::find_if(rows, [](const JsonValue &row) {
    return std::get<std::string>(member(row, "predicate_id").storage) ==
           "cpp_hip.rocm_hip.hipblaslt.target_identity_observed";
  });
  if (target == rows.end()) {
    throw std::runtime_error("fixture target identity predicate is absent");
  }
  for (const auto &argument : std::get<JsonValue::Array>(
           member(member(*target, "evidence_reference"), "producer_argv")
               .storage)) {
    recorded.producer_argv.push_back(std::get<std::string>(argument.storage));
  }
  return recorded;
}

} // namespace kamerton::hip::runner::capability_test_support
