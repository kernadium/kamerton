#pragma once

#include "kamerton/artifacts/publication.hpp"
#include "kamerton/configuration/configuration.hpp"
#include "kamerton/contracts/protocol/common_selftest_input.hpp"
#include "kamerton/runner/selftest_execution.hpp"

namespace kamerton::hip::runner::detail {

using ::kamerton::runner::admit_selftest_configuration;

void require_private_selftest_execution(
    const ::kamerton::contracts::protocol::detail::JsonValue &execution);

[[nodiscard]] ::kamerton::runner::CommonSelftestExecutor
    execute_common_selftest;

} // namespace kamerton::hip::runner::detail
