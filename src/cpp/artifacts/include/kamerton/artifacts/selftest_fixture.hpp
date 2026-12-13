#pragma once

#include "kamerton/artifacts/selftest_catalog.hpp"

namespace kamerton::artifacts {

/** Input-only dependency closure and separately retained exact-byte answer.
 * Numerical expectations are never smuggled into execution dependencies. */
struct SelftestFixture final {
  ArtifactPayload input;
  std::vector<ArtifactPayload> dependencies;
  std::vector<std::byte> exact_expected;
};

[[nodiscard]] SelftestFixture
load_selftest_fixture(const SelftestCatalog &catalog,
                      const contracts::protocol::detail::JsonValue &value);

/** Load an already admitted declaration's ordered fixtures. Selection, engine
 * route admission and execution remain with the caller. */
[[nodiscard]] std::vector<SelftestFixture> load_selftest_fixtures(
    const SelftestCatalog &catalog,
    const contracts::protocol::detail::JsonValue::Array &rows);

} // namespace kamerton::artifacts
