#pragma once

#include <string>
#include <string_view>

#include "capability_route.hpp"

// Helpers shared by capability_evidence.cpp and capability_topology.cpp. The
// inline namespace gives them external linkage under names distinct from the
// same-named helpers of other runner sources, while unqualified lookup inside
// detail still finds them.

namespace kamerton::hip::runner::detail::inline evidence_internal {

/** The published evidence every reference binds: its declared identity,
 * exact bytes, producer, and the device it was observed on. JSON values are
 * rebuilt for every use, never copied (JsonValue copies are recursive). */
struct EvidenceBinding final {
  const ::kamerton::contracts::protocol::OutputDeclaration *declaration;
  std::string byte_count;
  std::string sha256;
  const CapabilityPublication *publication;
  const configuration::ExecutionConfiguration *execution;
  std::string architecture;
  std::string_view target_scheme;
  std::string_view provider_route_id;
};

/** Where one reference points and the identity its delta binds. */
struct ReferenceTarget final {
  std::string_view pointer;
  std::string_view identity;
};

using ::kamerton::configuration::json_fields::append;
using ::kamerton::configuration::json_fields::text;
[[nodiscard]] JsonValue object(JsonObject value);
[[nodiscard]] JsonValue runtime_query_reference(const EvidenceBinding &binding,
                                                const ReferenceTarget &target);
[[nodiscard]] std::string runtime_query_id(std::string_view subject);
[[nodiscard]] JsonValue
topology_queries(const RuntimeDeviceObservation &device);
[[nodiscard]] JsonValue topology(const EvidenceBinding &binding,
                                 const RuntimeDeviceObservation &device);

} // namespace kamerton::hip::runner::detail::inline evidence_internal
