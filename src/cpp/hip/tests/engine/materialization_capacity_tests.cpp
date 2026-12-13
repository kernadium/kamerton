#include "doctest/doctest.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include "../../../test/test_assertion_support.hpp"
#include "../../source/engine/engine_internal.hpp"
#include "engine_test_support.hpp"

namespace {
namespace engine = kamerton::hip::engine;
namespace support = engine::test_support;
namespace configuration = kamerton::configuration;

class TemporaryProc final {
public:
  TemporaryProc() : directory_("kamerton-materialization") {}
  [[nodiscard]] const std::filesystem::path &root() const noexcept {
    return directory_.path();
  }
  void write(std::string_view path, std::string_view value) const {
    const auto destination = root() / path;
    std::filesystem::create_directories(destination.parent_path());
    std::ofstream output(destination);
    if (!(output << value)) {
      throw std::runtime_error("cannot create synthetic runtime-query fixture");
    }
  }
  void write_cgroup(std::string_view cgroup, std::string_view mount_source,
                    std::string_view memory_max) const {
    write("proc/meminfo", "MemTotal: 8192 kB\n");
    write("proc/self/cgroup", std::string(cgroup) + "\n");
    write("proc/self/mountinfo", "1 0 0:1 " + std::string(mount_source) + " " +
                                     (root() / "group").string() +
                                     " rw - cgroup2 cgroup rw\n");
    write("group/memory.max", std::string(memory_max) + "\n");
  }

private:
  kamerton::test::TemporaryDirectory directory_;
};

TEST_CASE(
    "Should admit network2 when known parameter bytes fit the capacity limit") {
  // Given: The actual target shape, without allocating its parameter storage.
  const configuration::ModelConfiguration model(32, 768, 2048, 16, 1, false,
                                                1.0e-6);
  // When: Only fixed GRAPH-001 role prototypes are queried.
  const auto bytes =
      engine::capacity::known_parameter_materialization_bytes(model);
  // Then: Actual inline entry metadata is counted beyond the FP32 payload.
  CHECK(bytes > 302143488U);
  CHECK_NOTHROW(engine::capacity::require_parameter_materialization(
      model,
      engine::capacity::MaterializationLimit{8ULL << 30U, "TEST_ONLY:limit"}));
}

TEST_CASE("Should refuse known bytes when a huge lawful lazy plan exceeds an "
          "injected limit") {
  // Given: A legal hundred-million-block lazy plan and a tiny capacity limit.
  const configuration::ModelConfiguration model(1, 1, 1, 100000000, 1, false,
                                                1.0e-6);
  // When: Materialization admission uses constant-work role multiplicities.
  try {
    engine::capacity::require_parameter_materialization(
        model, engine::capacity::MaterializationLimit{1U, "TEST_ONLY:limit"});
    FAIL("known bytes must be refused before any registry materialization");
  } catch (const engine::EngineError &error) {
    // Then: Existing typed allocation refusal preserves extent, limit and query
    // source.
    CHECK(error.code() == engine::EngineErrorCode::allocation_failed);
    CHECK(std::string(error.what()).contains("known-byte lower bound"));
    CHECK(std::string(error.what())
              .contains("exceeds limit 1 from TEST_ONLY:limit"));
  }
}

TEST_CASE("Should reject the native initializer when its capacity limit is too "
          "small") {
  // Given: A bounded actual initializer, safe even if this ordering control
  // regresses.
  const auto admitted = support::tiny_configuration();
  // When: The native entry point receives an injected runtime limit.
  // Then: It refuses before its reserve, execution normal battery or parameter
  // loop.
  try {
    static_cast<void>(engine::detail::initialize_parameter_registry(
        admitted.model_configuration(), support::initialization(0U),
        engine::capacity::MaterializationLimit{1U, "TEST_ONLY:limit"}));
    FAIL("the initializer must refuse its known bytes before materialization");
  } catch (const engine::EngineError &error) {
    CHECK(error.code() == engine::EngineErrorCode::allocation_failed);
    CHECK(std::string(error.what())
              .contains("exceeds limit 1 from TEST_ONLY:limit"));
  }
}

TEST_CASE("Should preserve lazy legality when the optional runtime query is "
          "unknown") {
  // Given: No physical/process limit was observed for this lawful model.
  const configuration::ModelConfiguration model(1, 1, 1, 100000000, 1, false,
                                                1.0e-6);
  // When: Only the optional preflight is requested, not real allocation.
  CHECK_NOTHROW(
      engine::capacity::require_parameter_materialization(model, std::nullopt));
  // Then: Its huge plan stays legal; allocator failure remains a separate
  // backstop.
  CHECK(configuration::plan_parameter_shapes(model).size() == 400000003U);
}

TEST_CASE(
    "Should refuse state copies when the injected capacity is too small") {
  // Given: the state-codec owner and actual bounded model, not huge allocation.
  const auto model = support::tiny_configuration().model_configuration();
  // When: its copy/record inventory exceeds an injected limit.
  try {
    engine::capacity::require_state_materialization(
        model, 2U, 1U,
        engine::capacity::MaterializationLimit{1U, "TEST_ONLY:state"});
    FAIL("state copies must refuse before materialization");
  } catch (const engine::EngineError &error) {
    // Then: the same typed allocation refusal preserves its source.
    CHECK(error.code() == engine::EngineErrorCode::allocation_failed);
    CHECK(std::string(error.what()).contains("TEST_ONLY:state"));
  }
}

TEST_CASE("Should honor the finite visible ancestor when its process cgroup "
          "child says max") {
  // Given: An owned synthetic proc hierarchy with a finite visible parent.
  TemporaryProc fixture;
  fixture.write_cgroup("0::/parent/child", "/", "max");
  fixture.write("group/parent/memory.max", "1048576\n");
  fixture.write("group/parent/child/memory.max", "max\n");
  // When: The production runtime query walks all visible ancestors.
  auto limit = engine::capacity::query_host_materialization_limit(
      (fixture.root() / "proc").string());
  // Then: Child max does not erase a finite ancestor or a tighter physical
  // bound.
  REQUIRE(limit.has_value());
  CHECK(limit->bytes == (1U << 20U));
  CHECK(limit->source.ends_with("parent/memory.max"));
  fixture.write("proc/meminfo", "MemTotal: 4 kB\n");
  limit = engine::capacity::query_host_materialization_limit(
      (fixture.root() / "proc").string());
  REQUIRE(limit.has_value());
  CHECK(limit->bytes == 4096U);
}

TEST_CASE("Should keep an unknown query when physical and process limits are "
          "unreadable") {
  // Given: No usable synthetic runtime-query files.
  TemporaryProc fixture;
  // When: The optional query reads only that absent hierarchy.
  const auto limit = engine::capacity::query_host_materialization_limit(
      (fixture.root() / "proc").string());
  // Then: Missing knowledge is not converted into a capability refusal.
  CHECK_FALSE(limit.has_value());
}

TEST_CASE("Should refuse materialization when the process cgroup has a finite "
          "zero limit") {
  // Given: Zero is a real memory.max value, not the spelling max or unknown.
  TemporaryProc fixture;
  fixture.write_cgroup("0::/scope", "/", "0");
  const auto limit = engine::capacity::query_host_materialization_limit(
      (fixture.root() / "proc").string());
  REQUIRE(limit.has_value());
  REQUIRE(limit->bytes == 0U);
  // When: The actual bounded initializer uses this observed zero before
  // reserve.
  const auto admitted = support::tiny_configuration();
  try {
    static_cast<void>(engine::detail::initialize_parameter_registry(
        admitted.model_configuration(), support::initialization(0U), limit));
    FAIL("zero capacity must refuse before materialization");
  } catch (const engine::EngineError &error) {
    // Then: The typed resource failure preserves the exact finite limit.
    CHECK(error.code() == engine::EngineErrorCode::allocation_failed);
    CHECK(std::string(error.what())
              .contains("exceeds limit 0 from runtime_query:"));
  }
}

TEST_CASE("Should honor a cgroup mount when the process is its exact root") {
  // Given: No descendant suffix is needed for exact-root membership.
  TemporaryProc fixture;
  fixture.write_cgroup("0::/scope", "/scope", "1048576");
  // When: The process belongs exactly to the mounted subtree root.
  const auto limit = engine::capacity::query_host_materialization_limit(
      (fixture.root() / "proc").string());
  // Then: Its own finite limit wins over physical capacity.
  REQUIRE(limit.has_value());
  CHECK(limit->bytes == (1U << 20U));
}

TEST_CASE(
    "Should skip an unrelated mounted cgroup when deriving the process limit") {
  // Given: An unrelated bind-mounted subtree advertises zero capacity.
  TemporaryProc fixture;
  fixture.write_cgroup("0::/scope/child", "/unrelated", "0");
  // When: Mapping the process cannot establish membership in this mount.
  auto limit = engine::capacity::query_host_materialization_limit(
      (fixture.root() / "proc").string());
  // Then: The unrelated zero is ignored; MemTotal still must be positive.
  REQUIRE(limit.has_value());
  CHECK(limit->bytes == (8U << 20U));
  fixture.write("proc/meminfo", "MemTotal: 0 kB\n");
  limit = engine::capacity::query_host_materialization_limit(
      (fixture.root() / "proc").string());
  CHECK_FALSE(limit.has_value());
}

TEST_CASE("Should retain exact prototype multiplicities when lawful parameter "
          "plans are huge") {
  // Given: ordinary, network-2 and maximum-depth plans, with optional output
  // bias.
  struct Case final {
    std::int32_t blocks;
    bool bias;
  };
  const std::array cases{Case{1, false}, Case{16, false}, Case{16, true},
                         Case{100'000'000, false}};
  for (const auto &row : cases) {
    CAPTURE(row.blocks);
    CAPTURE(row.bias);
    const configuration::ModelConfiguration model(1, 1, 1, row.blocks, 1,
                                                  row.bias, 1.0e-6);
    std::uint64_t visits = 0U;
    std::uint64_t represented = 0U;
    // When: preflight visits role prototypes rather than expanding the lazy
    // inventory.
    engine::capacity::visit_parameter_prototypes(
        model, [&](const auto &, std::uint64_t count) {
          if (++visits > 8U) {
            throw std::runtime_error(
                "prototype visitor expanded the parameter inventory");
          }
          represented += count;
        });
    // Then: every logical parameter is represented with at most eight visits.
    CHECK(visits == (row.bias ? 8U : 7U));
    CHECK(represented == configuration::plan_parameter_shapes(model).size());
  }
}

} // namespace
