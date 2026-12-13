#include "private_capabilities.hpp"

#include <array>

#include "kamerton/runner/protocol_command.hpp"

namespace kamerton::kokkos::runner::detail::capability_detail {
namespace {
constexpr std::array<std::string_view, 9U> facts{
    "compute_unit_count",           "wave_width",
    "cache_hierarchy.l1.capacity",  "cache_hierarchy.l1.line_size",
    "cache_hierarchy.l2.capacity",  "cache_hierarchy.l2.line_size",
    "cache_hierarchy.llc.capacity", "cache_hierarchy.llc.line_size",
    "shared_memory_size",
};
constexpr std::array<std::string_view, 9U> properties{
#ifdef KAMERTON_KOKKOS_BACKEND_OPENMP
    "", "", "", "", "", "", "", "", "",
#else
    "multiProcessorCount", "warpSize", "", "", "", "", "", "",
    "sharedMemPerBlock",
#endif
};

std::uint64_t observed(const Binding &binding, std::size_t index) {
#ifdef KAMERTON_KOKKOS_BACKEND_OPENMP
  // OpenMP exposes active execution concurrency as runtime configuration
  // evidence rather than a hardware topology query; all nine hardware slots
  // stay not_exposed.
  static_cast<void>(binding);
  static_cast<void>(index);
  return 0U;
#else
  const auto &runtime = binding.assessment->runtime;
  if (index == 0U) {
    return runtime.compute_unit_count;
  }
  if (index == 1U) {
    return runtime.wave_width;
  }
  if (index == 8U) {
    return runtime.shared_memory_per_block;
  }
  // Neither backend exposes a complete cache capacity tuple or line sizes.
  return 0U;
#endif
}

JsonValue slot(const Binding &binding,
               const contracts::protocol::ArtifactReference &evidence,
               std::size_t index) {
  const auto value = observed(binding, index);
  const auto pointer = "/topology_queries/" + std::to_string(index) +
                       (value == 0U ? "/query_result" : "/value");
  const auto query =
      "cpp_kokkos.runtime_query.topology." + std::string(facts.at(index));
  JsonObject result;
  append(result, "slot_state",
         {.storage = std::string(value == 0U ? "not_exposed" : "reported")});
  if (value == 0U) {
    append(result, "reason_code",
           {.storage = std::string("runtime_query_not_exposed")});
    append(result, "non_exposure_evidence",
           evidence_reference(binding, evidence,
                              {.pointer = pointer, .identity = query}));
  } else {
    append(result, "value", {.storage = std::to_string(value)});
    append(result, "provenance",
           evidence_reference(binding, evidence,
                              {.pointer = pointer, .identity = query}));
  }
  return {.storage = std::move(result)};
}
} // namespace

JsonValue topology_queries(const Binding &binding) {
  JsonValue::Array queries;
  for (std::size_t index = 0U; index < facts.size(); ++index) {
    const auto value = observed(binding, index);
    JsonObject query;
    append(query, "fact_id", {.storage = std::string(facts[index])});
    append(query, "query_result",
           {.storage = std::string(value == 0U ? "not_exposed" : "reported")});
    if (value == 0U) {
      append(query, "reason_code",
             {.storage = std::string("runtime_query_not_exposed")});
    } else {
      append(query, "runtime_property",
             {.storage = std::string(properties[index])});
      append(query, "value", {.storage = std::to_string(value)});
    }
    queries.push_back({.storage = std::move(query)});
  }
  return {.storage = std::move(queries)};
}

JsonValue topology(const Binding &binding,
                   const contracts::protocol::ArtifactReference &evidence) {
  return ::kamerton::runner::compose_capability_topology(
      [&](std::size_t index) { return slot(binding, evidence, index); });
}
} // namespace kamerton::kokkos::runner::detail::capability_detail
