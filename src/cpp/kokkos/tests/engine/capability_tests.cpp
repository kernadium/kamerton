#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <string>
#include <type_traits>

#include "../../source/engine/capability_assessment.hpp"
#include "../../source/runner/capability/capability_witnesses.hpp"
#include "kamerton/contracts/element_data_type.hpp"
#include "kamerton/determinism/strict_scalar_math.hpp"
#include "kamerton/kokkos/engine/capabilities.hpp"
#include "kamerton/kokkos/engine/error.hpp"

namespace contracts = kamerton::contracts;
namespace determinism = kamerton::determinism;
namespace engine = kamerton::kokkos::engine;

namespace {

using DataTypeCapabilities = std::array<engine::DataTypeCapability, 2U>;
static_assert(std::copy_constructible<engine::CapabilitySnapshot>);
static_assert(
    std::is_same_v<decltype(std::declval<const engine::CapabilitySnapshot &>()
                                .data_type_capabilities()),
                   const DataTypeCapabilities &>);

void check_retained_witness_shape(
    const engine::detail::CapabilityAssessment &assessment) {
  namespace wire = contracts::protocol::detail;
  const auto value =
      kamerton::kokkos::runner::detail::capability_witness_results(assessment);
  const auto bytes = wire::canonicalize_protocol_json(value);
  const auto retained = wire::parse_protocol_json(bytes);
  const auto &rows = wire::require_array(retained, "execution witnesses");
  REQUIRE(rows.size() == 25U);
  constexpr std::array<std::string_view, 4U> fields{
      "expected_bits", "observed_bits", "passed", "witness_id"};
  for (const auto &row : rows) {
    const auto &object = wire::require_object(row, "witness");
    CHECK_NOTHROW(wire::require_exact_fields(object, fields, "witness"));
    const auto &expected = wire::require_string(
        wire::required(object, "expected_bits", "witness"), "expected");
    const auto &observed = wire::require_string(
        wire::required(object, "observed_bits", "witness"), "observed");
    CHECK(expected.size() == 16U);
    CHECK(observed == expected);
    CHECK(wire::require_boolean(wire::required(object, "passed", "witness"),
                                "passed"));
  }
  const auto &first = wire::require_object(rows.front(), "first witness");
  const auto &last = wire::require_object(rows.back(), "last witness");
  CHECK(wire::require_string(wire::required(first, "witness_id", "witness"),
                             "id") == "binary64_operation_store");
  CHECK(wire::require_string(wire::required(last, "witness_id", "witness"),
                             "id") == "log_maximum_finite");
}

[[nodiscard]] engine::CapabilitySnapshot snapshot_from_local_identity() {
  const std::string local_provider_identity = "temporary.local.provider";
  return engine::CapabilitySnapshot(
      true, local_provider_identity,
      DataTypeCapabilities{
          engine::DataTypeCapability(contracts::ElementDataType::bfloat16, {}),
          engine::DataTypeCapability(
              contracts::ElementDataType::binary32,
              {.type_present = contracts::CapabilityAnswer::proven_true}),
      },
      false, false, false);
}

[[nodiscard]] bool refuses_without_initialized_context() noexcept {
  try {
    static_cast<void>(engine::query_capabilities());
  } catch (const engine::EngineError &error) {
    return error.code() ==
           engine::EngineErrorCode::unsupported_execution_profile;
  } catch (...) {
    return false;
  }
  return false;
}

TEST_CASE("Should retain capability observations when the selected HIP route "
          "executes") {
  // Given: one result was built from a provider identity that is now destroyed.
  const engine::CapabilitySnapshot retained = snapshot_from_local_identity();
  CHECK(retained.strict_scalar_provider_identity() ==
        "temporary.local.provider");

  // And: main owns one selected live Kokkos/HIP context around doctest.
  REQUIRE(Kokkos::is_initialized());

  // When: that context is queried twice.
  const auto assessment = engine::detail::observe_capability_assessment();
  const engine::CapabilitySnapshot &first = assessment.snapshot;
  const engine::CapabilitySnapshot second = engine::query_capabilities();

  // Then: executed FP32/BF16 stores and the scalar mechanism are reported,
  // independently of unsupported acceleration and matrix-core routes.
  CHECK_FALSE(assessment.runtime.runtime_architecture.empty());
  CHECK(assessment.runtime.device_ordinal >= 0);
  CHECK(assessment.runtime.binary32_store_add.observed_stored_bits ==
        0x3fe0'0000U);
  CHECK(assessment.runtime.bfloat16_store_add[0U].observed_stored_bits ==
        0x3fa0U);
  CHECK(assessment.runtime.bfloat16_store_add[1U].observed_stored_bits ==
        0x3fa2U);
  REQUIRE(assessment.scalar_witnesses.size() == 25U);
  CHECK(std::ranges::all_of(assessment.scalar_witnesses,
                            &determinism::StrictScalarWitnessResult::passed));
  check_retained_witness_shape(assessment);
  CHECK(first.strict_scalar_semantics_supported());
  CHECK(first.strict_scalar_provider_identity() ==
        determinism::strict_scalar_provider_identity);
  const auto &data_types = first.data_type_capabilities();
  REQUIRE(data_types.size() == 2U);
  CHECK(data_types[0U].element_data_type() ==
        contracts::ElementDataType::bfloat16);
  CHECK(data_types[0U].type_present() ==
        contracts::CapabilityAnswer::proven_true);
  CHECK(data_types[1U].element_data_type() ==
        contracts::ElementDataType::binary32);
  CHECK(data_types[1U].type_present() ==
        contracts::CapabilityAnswer::proven_true);
  for (const engine::DataTypeCapability &capability : data_types) {
    CHECK(capability.library_accelerated() ==
          contracts::CapabilityAnswer::not_claimed);
    CHECK(capability.native_matrix_core_on_this_device() ==
          contracts::CapabilityAnswer::not_claimed);
  }
  CHECK(first.runtime_topology_exposed());
  CHECK_FALSE(first.vector_instruction_route_present());
  CHECK_FALSE(first.software_managed_shared_memory_route_present());
  CHECK(second.strict_scalar_provider_identity() ==
        first.strict_scalar_provider_identity());
  CHECK(second.data_type_capabilities()[1U].type_present() ==
        data_types[1U].type_present());
}

} // namespace

int main(int argument_count, char **argument_values) {
  if (!refuses_without_initialized_context()) {
    return 1;
  }
  Kokkos::ScopeGuard kokkos_scope;
  doctest::Context context(argument_count, argument_values);
  return context.run();
}
