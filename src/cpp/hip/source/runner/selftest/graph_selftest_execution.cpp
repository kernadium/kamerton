#include "graph_selftest_execution.hpp"

#include "private_selftest.hpp"

#include <array>

#include "../capability/capability_route.hpp"
#include "../forward_internal.hpp"
#include "common_selftest_execution.hpp"
#include "kamerton/hip/engine/state.hpp"
#include "kamerton/runner/selftest_execution.hpp"

namespace kamerton::hip::runner::detail {
namespace {
namespace protocol = ::kamerton::contracts::protocol;
namespace artifacts = ::kamerton::artifacts;

artifacts::ArtifactPayload source_role(const artifacts::ArtifactPayload &source,
                                       std::string role) {
  const auto &reference = source.reference();
  return {{std::move(role), reference.contract_id(), reference.media_type(),
           reference.path(), reference.byte_count(), reference.sha256()},
          {source.bytes().begin(), source.bytes().end()}};
}

} // namespace

GraphSelftestObservations
execute_graph_selftest(std::span<const std::byte> fixture_bytes,
                       const protocol::ArtifactReference &selected,
                       std::span<const artifacts::ArtifactPayload> dependencies,
                       const JsonValue &execution) {
  const auto admitted = ::kamerton::runner::admit_graph_selftest(
      fixture_bytes, selected, dependencies, execution,
      private_selftest_admission());
  const auto owner = engine::load_parameters(
      admitted.configuration, admitted.parameters->bytes(),
      admitted.parameters->reference().sha256());
  return observe_private_graph(admitted.configuration, owner, *admitted.input,
                               *admitted.target);
}

GraphSelftestObservations
observe_private_graph(const configuration::AdmittedConfiguration &configuration,
                      engine::InitializedEngine const &owner,
                      const artifacts::ArtifactPayload &input,
                      const artifacts::ArtifactPayload &target,
                      bool observe_cache) {
  const std::array inputs{
      source_role(input, "input"),
      source_role(target, "target"),
  };
  require_device_route_capabilities(owner.execution_configuration());
#ifdef KAMERTON_HAS_HIP_DEVICE
  auto backward = compute_device_backward_records(configuration, inputs, owner,
                                                  nullptr, observe_cache);
  return {
      .activation_cache = std::move(backward.activation_cache),
      .backward = std::move(backward.backward),
      .gradients = std::move(backward.gradients),
  };
#else
  static_cast<void>(configuration);
  static_cast<void>(inputs);
  static_cast<void>(observe_cache);
  throw engine::EngineError(
      engine::EngineErrorCode::graph_operation_refused,
      "this executable was built without the HIP device route");
#endif
}

} // namespace kamerton::hip::runner::detail
