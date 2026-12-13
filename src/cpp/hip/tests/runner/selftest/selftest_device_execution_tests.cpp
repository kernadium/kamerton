#include "doctest/doctest.h"

#include <algorithm>
#include <iostream>
#include <string>
#include <string_view>

#include "../../../../test/common_selftest_test_support.hpp"
#include "../../../../test/graph_selftest_test_support.hpp"
#include "../../../../test/optimizer_selftest_test_support.hpp"
#include "../../../../test/process_test_support.hpp"
#include "../../../source/backend/hip_device/hip_device_types.hpp"
#include "../../../source/runner/runner_internal.hpp"
#include "../../../source/runner/selftest/common_selftest_execution.hpp"
#include "../../../source/runner/selftest/graph_selftest_execution.hpp"
#include "../../../source/runner/selftest/optimizer_selftest_execution.hpp"
#include "../../../source/runner/tensor_io_internal.hpp"

namespace {
namespace detail = kamerton::hip::runner::detail;
namespace protocol = kamerton::contracts::protocol;
namespace graph_support = kamerton::graph_selftest_test_support;
namespace optimizer_support = kamerton::optimizer_selftest_test_support;

TEST_CASE("Should observe retained common words when the actual HIP "
          "production fork owns private selftest execution") {
  // Given: original designated inputs, independent raw answers, real routes.
  const auto fixtures =
      kamerton::common_selftest_test_support::retained_fixtures(
          KAMERTON_RUNNER_REPOSITORY);
  for (const auto &route : detail::declared_execution_routes()) {
    const auto execution = detail::parse_requested_execution(route);
    if (execution.target().backend_id != "rocm_hip") {
      continue;
    }
    const auto device = kamerton::hip::backend::query_runtime_device();
    REQUIRE(device.available);
    std::cout << "private HIP common route="
              << execution.target().configuration_id
              << " ordinal=" << device.device_ordinal
              << " architecture=" << device.architecture
              << " name=" << device.device_name << '\n';
    const auto directory = kamerton::test::process::case_directory(
        "private-hip-common-" + execution.data_types().compute);
    for (const auto &fixture : fixtures) {
      // When: the production primitive/initializer executes on this route.
      const auto observed = detail::execute_common_selftest(
          fixture.input.bytes(), fixture.input.reference(),
          fixture.dependencies, route);
      kamerton::test::process::write_fixture(
          directory / (fixture.input.reference().name() + ".bin"), observed);
      // Then: retained actual observations reproduce all four raw answers.
      CHECK(observed == fixture.expected);
    }
    std::cout << "private HIP common observations=" << directory << '\n';
  }
}

TEST_CASE("Should execute retained graph observations when the private native "
          "selftest selects actual production routes") {
  // Given: selected templates/manifests and independently retained answers.
  const auto fixtures =
      graph_support::retained_fixtures(KAMERTON_RUNNER_REPOSITORY);
  // When: actual graph math executes without expected packs/tolerances.
  graph_support::for_each_replayed_fixture(
      detail::declared_execution_routes(), fixtures,
      detail::parse_requested_execution,
      protocol::decode_graph_selftest_template, detail::execute_graph_selftest,
      [](const auto &, const auto &fixture, const auto &observed,
         const auto &replay) {
        // Then: complete native observations repeat across both runs and
        // preserve the selected comparison inventory. This is not a TOL
        // verdict.
        CHECK(observed.activation_cache == replay.activation_cache);
        CHECK(observed.backward == replay.backward);
        CHECK(observed.gradients == replay.gradients);
        graph_support::check_tensor_inventory(observed.gradients,
                                              fixture.expected_gradients, true);
        REQUIRE(observed.backward.size() == 2U);
        for (const auto &record : observed.backward) {
          const auto *answer = fixture.expected_backward.find(record.name());
          REQUIRE(answer != nullptr);
          CHECK(std::ranges::equal(record.shape(), answer->shape()));
        }
        for (const auto &answer : fixture.expected_forward.records()) {
          CAPTURE(answer.name());
          auto name = answer.name();
          if (name == "prediction") {
            name = "output";
          } else {
            constexpr std::string_view suffix = "next_residual_stream";
            REQUIRE(name.ends_with(suffix));
            name.replace(name.size() - suffix.size(), suffix.size(),
                         "residual_stream");
          }
          const auto found =
              std::ranges::find(observed.activation_cache, name,
                                &kamerton::tensorpack::TensorRecord::name);
          REQUIRE(found != observed.activation_cache.end());
          CHECK(std::ranges::equal(found->shape(), answer.shape()));
        }
      });
}

TEST_CASE("Should observe retained graph tensors when the actual HIP "
          "production fork owns private selftest execution") {
  // Given: designated material and the engine's complete real device route.
  const auto fixtures =
      graph_support::retained_fixtures(KAMERTON_RUNNER_REPOSITORY);
  // When: the ordinary HIP backend, not a CPU sibling, executes.
  graph_support::for_each_observed_fixture(
      detail::declared_execution_routes(), fixtures, "rocm_hip",
      detail::parse_requested_execution,
      protocol::decode_graph_selftest_template, detail::execute_graph_selftest,
      [](const auto &execution, const auto &fixture, const auto &observed) {
        const auto directory = kamerton::test::process::case_directory(
            "private-hip-graph-" + execution.data_types().compute);
        kamerton::test::process::write_fixture(
            directory / "activation-cache.tp",
            detail::tensor_io_internal::encode_records(
                observed.activation_cache));
        kamerton::test::process::write_fixture(
            directory / "backward.tp",
            detail::tensor_io_internal::encode_records(observed.backward));
        kamerton::test::process::write_fixture(
            directory / "gradients.tp",
            detail::tensor_io_internal::encode_records(observed.gradients));
        std::cout << "private HIP graph observations=" << directory << '\n';
        // Then: actual readbacks preserve the selected private inventory.
        CHECK_FALSE(observed.activation_cache.empty());
        CHECK(observed.backward.size() == 2U);
        graph_support::check_tensor_inventory(observed.gradients,
                                              fixture.expected_gradients, true);
      });
}

TEST_CASE("Should observe optimizer fixture states when the actual HIP "
          "production fork owns private selftest execution") {
  // Given: the explicit source-state and input fixtures declared for this case.
  const auto fixtures =
      optimizer_support::retained_fixtures(KAMERTON_RUNNER_REPOSITORY);
  // When: kamerton::optimizer_selftest_test_support::retained_fixtures
  // executes against the HIP ordinary route.
  graph_support::for_each_observed_fixture(
      detail::declared_execution_routes(), fixtures, "rocm_hip",
      detail::parse_requested_execution,
      protocol::decode_optimizer_selftest_template,
      detail::execute_optimizer_selftest,
      [](const auto &execution, const auto &fixture, const auto &observations) {
        // Then: the checks verify observe optimizer fixture states.
        REQUIRE(observations.size() == 8U);
        const auto directory = kamerton::test::process::case_directory(
            "private-hip-optimizer-" + execution.data_types().compute);
        for (std::size_t index = 0U; index < observations.size(); ++index) {
          const auto &observed = observations[index];
          kamerton::test::process::write_optimizer_observation(
              directory, observed.optimizer_variant, observed.apply_index,
              observed.next.parameters, observed.next.state_tensorpack,
              observed.next.descriptor, observed.next.ledger);
          optimizer_support::check_optimizer_observation_slot(
              index, observed.optimizer_variant, observed.apply_index,
              observed.update_count, observed.next.parameters,
              observed.next.state_tensorpack, fixture.expected[index], false);
        }
        std::cout << "private HIP optimizer observations=" << directory << '\n';
      });
}

TEST_CASE("Should observe both optimizer variants and four applies when "
          "private native selftest invokes production math") {
  // Given: selected starting state/source/freeze inputs, independent answers.
  const auto fixtures =
      optimizer_support::retained_fixtures(KAMERTON_RUNNER_REPOSITORY);
  // When: actual graph gradients and actual ordinary optimizer applies
  // execute; expected gradients/next state never enter execution.
  graph_support::for_each_replayed_fixture(
      detail::declared_execution_routes(), fixtures,
      detail::parse_requested_execution,
      protocol::decode_optimizer_selftest_template,
      detail::execute_optimizer_selftest,
      [](const auto &, const auto &fixture, const auto &observations,
         const auto &replay) {
        // Then: all eight retained source applies have deterministic complete
        // next-state observations and exact counts. This is not a TOL verdict.
        REQUIRE(observations.size() == 8U);
        REQUIRE(replay.size() == observations.size());
        for (std::size_t index = 0U; index < observations.size(); ++index) {
          const auto &observed = observations[index];
          CHECK(observed.next.parameters == replay[index].next.parameters);
          CHECK(observed.next.state_tensorpack ==
                replay[index].next.state_tensorpack);
          CHECK(observed.next.descriptor == replay[index].next.descriptor);
          CHECK(observed.next.ledger == replay[index].next.ledger);
          optimizer_support::check_optimizer_observation_slot(
              index, observed.optimizer_variant, observed.apply_index,
              observed.update_count, observed.next.parameters,
              observed.next.state_tensorpack, fixture.expected[index]);
        }
      });
}

} // namespace
