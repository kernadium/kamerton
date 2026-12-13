#include "doctest/doctest.h"

#include <algorithm>
#include <iostream>

#include "../../../../test/graph_selftest_test_support.hpp"
#include "../../../../test/optimizer_selftest_test_support.hpp"
#include "../../../../test/process_test_support.hpp"
#include "../../../source/runner/selftest/graph_selftest_execution.hpp"
#include "../../../source/runner/selftest/optimizer_selftest_execution.hpp"
#include "../../../source/runner/training/training_residency.hpp"
#include "kamerton/tensorpack/record_inventory.hpp"
#include "private_selftest_test_support.hpp"

namespace detail = kamerton::kokkos::runner::detail;
namespace protocol = kamerton::contracts::protocol;
namespace wire = protocol::detail;
namespace tensorpack = kamerton::tensorpack;
namespace process = kamerton::test::process;
namespace artifacts = kamerton::artifacts;
namespace graph_support = kamerton::graph_selftest_test_support;
namespace optimizer_support = kamerton::optimizer_selftest_test_support;

namespace {
void write_graph_observations(const std::filesystem::path &directory,
                              const detail::GraphSelftestObservations &graph) {
  for (const auto &[name, records] : {
           std::pair{"activation-cache.tp", &graph.activation_cache},
           std::pair{"backward.tp", &graph.backward},
       }) {
    process::write_fixture(
        directory / name,
        tensorpack::write_tensor_pack(
            *records, tensorpack::record_resource_budget(*records)));
  }
  process::write_fixture(directory / "gradients.tp", graph.gradients);
}

std::vector<wire::JsonValue> private_routes() {
  const auto source = detail::proposed_training_state_residency();
  std::vector<wire::JsonValue> result;
  for (const auto &row : wire::require_array(source, "private source routes")) {
    result.push_back(wire::required(wire::require_object(row, "route row"),
                                    "resolved_execution", "route row"));
  }
  return result;
}

void retain_coordinator_observation(
    const std::filesystem::path &directory,
    const detail::PrivateSelftestResult &result) {
  if (const auto *bytes =
          std::get_if<std::vector<std::byte>>(&result.observation)) {
    process::write_fixture(directory / (result.fixture_id + ".bytes"), *bytes);
  } else if (const auto *graph = std::get_if<detail::GraphSelftestObservations>(
                 &result.observation)) {
    write_graph_observations(directory, *graph);
  } else {
    for (const auto &apply :
         std::get<std::vector<detail::OptimizerApplyObservation>>(
             result.observation)) {
      process::write_optimizer_observation(
          directory, apply.optimizer_variant, apply.apply_index,
          apply.parameters, apply.checkpoint.state_tensorpack_bytes,
          apply.checkpoint.descriptor_bytes,
          apply.checkpoint.neuron_reset_generation_ledger_bytes);
    }
  }
}
} // namespace

TEST_CASE("Should execute one complete selected route when original Kokkos "
          "leaves own every row") {
  // Given: four common and two selected numerical rows; the full declaration
  // remains authenticated independently of this route's execution denominator.
  const auto inputs =
      kamerton::kokkos::runner::test_support::private_selftest_inputs();
  // When: one coordinator enters each production execution leaf once.
  const auto results =
      detail::private_selftest_callbacks()
          .driver(inputs.inventory, inputs.roster, inputs.execution)
          .execute(inputs.fixtures);
  const auto directory =
      process::case_directory("private-kokkos-coordinator-fp32");
  std::cout << "private Kokkos coordinator observations=" << directory << '\n';
  for (const auto &result : results) {
    retain_coordinator_observation(directory, result);
  }
  // Then: four exact results pass; numerical observations remain unqualified.
  REQUIRE(results.size() == inputs.fixtures.size());
  std::size_t exact_rows = 0U;
  std::size_t numerical_rows = 0U;
  for (const auto &result : results) {
    CAPTURE(result.fixture_id);
    if (const auto *bytes =
            std::get_if<std::vector<std::byte>>(&result.observation)) {
      CHECK_FALSE(bytes->empty());
      CHECK(result.disposition == artifacts::SelftestDisposition::passed);
      ++exact_rows;
    } else {
      CHECK(result.disposition == artifacts::SelftestDisposition::no_evidence);
      ++numerical_rows;
    }
  }
  CHECK(exact_rows == 4U);
  CHECK(numerical_rows == 2U);
  CHECK_FALSE(detail::private_selftest_callbacks()
                  .driver(inputs.inventory, inputs.roster, inputs.execution)
                  .passed(results));
}

TEST_CASE("Should observe selected graph tensors when actual Kokkos "
          "production math owns private selftest execution") {
  // Given: selected source inputs; answers remain independent controls.
  const auto fixtures = graph_support::retained_fixtures(".");
  // When: graph_support::retained_fixtures executes against every route.
  graph_support::for_each_observed_fixture(
      private_routes(), fixtures, {}, wire::parse_requested_execution,
      protocol::decode_graph_selftest_template, detail::execute_graph_selftest,
      [](const auto &execution, const auto &fixture, const auto &observed) {
        const auto directory = process::case_directory(
            "private-kokkos-graph-" + execution.data_types().compute);
        write_graph_observations(directory, observed);
        std::cout << "private Kokkos graph observations=" << directory << '\n';
        // Then: retain actual output even if a later inventory assertion fails.
        // The selected backward answer includes both phase output and parameter
        // gradients; production keeps those packs separate, as ordinary cpp_hip
        // does.
        CHECK_FALSE(observed.activation_cache.empty());
        const auto gradients =
            graph_support::read_tensor_pack(observed.gradients);
        auto complete_backward = observed.backward;
        complete_backward.insert(complete_backward.end(),
                                 gradients.records().begin(),
                                 gradients.records().end());
        graph_support::check_tensor_inventory(complete_backward,
                                              fixture.expected_backward);
        graph_support::check_tensor_inventory(gradients.records(),
                                              fixture.expected_gradients);
      });
}

TEST_CASE(
    "Should observe both optimizer variants and four selected applies "
    "when actual Kokkos production math owns private selftest execution") {
  // Given: selected original sources for both variants and four applies each.
  const auto fixtures = optimizer_support::retained_fixtures(".");
  // When: actual production graph, checkpoint and optimizer paths execute.
  graph_support::for_each_observed_fixture(
      private_routes(), fixtures, {}, wire::parse_requested_execution,
      protocol::decode_optimizer_selftest_template,
      detail::execute_optimizer_selftest,
      [](const auto &execution, const auto &fixture, const auto &observations) {
        REQUIRE(observations.size() == 8U);
        const auto directory = process::case_directory(
            "private-kokkos-optimizer-" + execution.data_types().compute);
        for (std::size_t index = 0U; index < observations.size(); ++index) {
          const auto &observed = observations[index];
          process::write_optimizer_observation(
              directory, observed.optimizer_variant, observed.apply_index,
              observed.parameters, observed.checkpoint.state_tensorpack_bytes,
              observed.checkpoint.descriptor_bytes,
              observed.checkpoint.neuron_reset_generation_ledger_bytes);
          // Then: the retained result binds each complete selected apply.
          optimizer_support::check_optimizer_observation_slot(
              index, observed.optimizer_variant, observed.apply_index,
              observed.update_count, observed.parameters,
              observed.checkpoint.state_tensorpack_bytes,
              fixture.expected[index]);
        }
        std::cout << "private Kokkos optimizer observations=" << directory
                  << '\n';
      });
}
