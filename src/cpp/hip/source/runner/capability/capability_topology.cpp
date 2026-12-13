#include "capability_evidence_internal.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include "kamerton/runner/protocol_command.hpp"

namespace kamerton::hip::runner::detail {
namespace {

constexpr std::string_view not_exposed_reason = "runtime_query_not_exposed";

/** The nine PROTOCOL-001 topology fact slots in capabilities.topology order,
 * with the hipDeviceProp_t member that exposes a complete value, if any. HIP
 * exposes no cache line size and only a total L2 size without its instance
 * count or sharing scope, so every cache slot is not exposed (as in
 * python_triton). */
struct TopologyFact final {
  std::string_view fact_id;
  std::string_view runtime_property;
};
constexpr std::array<TopologyFact, 9U> topology_facts{
    {
        {
            .fact_id = "compute_unit_count",
            .runtime_property = "multiProcessorCount",
        },
        {.fact_id = "wave_width", .runtime_property = "warpSize"},
        {.fact_id = "cache_hierarchy.l1.capacity", .runtime_property = ""},
        {.fact_id = "cache_hierarchy.l1.line_size", .runtime_property = ""},
        {.fact_id = "cache_hierarchy.l2.capacity", .runtime_property = ""},
        {.fact_id = "cache_hierarchy.l2.line_size", .runtime_property = ""},
        {.fact_id = "cache_hierarchy.llc.capacity", .runtime_property = ""},
        {.fact_id = "cache_hierarchy.llc.line_size", .runtime_property = ""},
        {
            .fact_id = "shared_memory_size",
            .runtime_property = "sharedMemPerBlock",
        },
    },
};

/** A reported topology value, or zero when the runtime exposed none. */
[[nodiscard]] std::uint64_t
topology_value(const RuntimeDeviceObservation &device,
               std::string_view runtime_property) {
  if (runtime_property == "multiProcessorCount") {
    return device.compute_unit_count;
  }
  if (runtime_property == "warpSize") {
    return device.wave_width;
  }
  if (runtime_property == "sharedMemPerBlock") {
    return device.shared_memory_per_block;
  }
  return 0U;
}

} // namespace

inline namespace evidence_internal {

[[nodiscard]] JsonValue
topology_queries(const RuntimeDeviceObservation &device) {
  JsonValue::Array queries;
  for (const auto fact : topology_facts) {
    JsonObject query;
    append(query, "fact_id", text(fact.fact_id));
    const std::uint64_t value = topology_value(device, fact.runtime_property);
    if (value != 0U) {
      append(query, "query_result", text("reported"));
      append(query, "runtime_property", text(fact.runtime_property));
      append(query, "value", text(std::to_string(value)));
    } else {
      append(query, "query_result", text("not_exposed"));
      append(query, "reason_code", text(not_exposed_reason));
    }
    queries.push_back(object(std::move(query)));
  }
  return {.storage = std::move(queries)};
}

} // namespace evidence_internal

namespace {

[[nodiscard]] JsonValue topology_slot(const EvidenceBinding &binding,
                                      const RuntimeDeviceObservation &device,
                                      std::size_t index) {
  const auto fact = topology_facts.at(index);
  const std::uint64_t value = topology_value(device, fact.runtime_property);
  const std::string prefix = "/topology_queries/" + std::to_string(index);
  const std::string query_id =
      runtime_query_id("topology." + std::string(fact.fact_id));
  JsonObject slot;
  if (value != 0U) {
    const std::string pointer = prefix + "/value";
    append(slot, "slot_state", text("reported"));
    append(slot, "value", text(std::to_string(value)));
    append(slot, "provenance",
           runtime_query_reference(binding,
                                   {.pointer = pointer, .identity = query_id}));
  } else {
    const std::string pointer = prefix + "/query_result";
    append(slot, "slot_state", text("not_exposed"));
    append(slot, "reason_code", text(not_exposed_reason));
    append(slot, "non_exposure_evidence",
           runtime_query_reference(binding,
                                   {.pointer = pointer, .identity = query_id}));
  }
  return object(std::move(slot));
}

} // namespace

inline namespace evidence_internal {

[[nodiscard]] JsonValue topology(const EvidenceBinding &binding,
                                 const RuntimeDeviceObservation &device) {
  return ::kamerton::runner::compose_capability_topology(
      [&](std::size_t index) { return topology_slot(binding, device, index); });
}

} // namespace evidence_internal

} // namespace kamerton::hip::runner::detail
