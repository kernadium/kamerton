#pragma once

#include <string>
#include <string_view>

#include "../../source/runner/capability/private_capabilities.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/contracts/protocol/request.hpp"

namespace capability_test {

kamerton::kokkos::engine::detail::CapabilityAssessment observation();
std::string text(const kamerton::contracts::protocol::detail::JsonObject &,
                 std::string_view);
kamerton::contracts::protocol::RunnerRequest
request(const kamerton::contracts::protocol::detail::JsonValue &);

} // namespace capability_test
