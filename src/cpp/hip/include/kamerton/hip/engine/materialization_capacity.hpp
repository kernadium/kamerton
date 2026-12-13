#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "kamerton/artifacts/host_memory_limit.hpp"
#include "kamerton/configuration/model_configuration.hpp"
#include "kamerton/configuration/parameter_shape_plan.hpp"

namespace kamerton::hip::engine::capacity {

/** Checked resource extents share the engine's typed overflow boundary. */
[[nodiscard]] std::uint64_t
checked_add(std::uint64_t left, std::uint64_t right,
            std::string_view context = "engine-state resource budget");
[[nodiscard]] std::uint64_t
checked_multiply(std::uint64_t left, std::uint64_t right,
                 std::string_view context = "engine-state resource budget");

/** Fixed GRAPH-001 roles with multiplicities, never an expanded lazy plan.
 * Every lawful block ordinal has the same eight-digit encoded name width. */
using ::kamerton::configuration::visit_parameter_prototypes;

using ::kamerton::artifacts::MaterializationLimit;
using ::kamerton::artifacts::query_host_materialization_limit;

/** Constant-work known-byte LOWER BOUND. sizeof is shallow; allocator and
 * transitive string/container overhead are not invented. */
[[nodiscard]] std::uint64_t known_parameter_materialization_bytes(
    const configuration::ModelConfiguration &model);
[[nodiscard]] std::uint64_t
known_parameter_payload_bytes(const configuration::ModelConfiguration &model);

void require_parameter_materialization(
    const configuration::ModelConfiguration &model,
    const std::optional<MaterializationLimit> &limit);

void require_known_materialization(
    std::uint64_t bytes, const std::optional<MaterializationLimit> &limit,
    std::string_view role);

/** State-codec peak before copies/records are materialized; injected limits
 * exercise the same owner guard without changing runtime query semantics. */
void require_state_materialization(
    const configuration::ModelConfiguration &model,
    std::uint64_t payload_copies, std::uint64_t registries,
    const std::optional<MaterializationLimit> &limit);

} // namespace kamerton::hip::engine::capacity
