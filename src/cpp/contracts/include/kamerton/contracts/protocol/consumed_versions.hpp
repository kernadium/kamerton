#pragma once

#include "kamerton/contracts/protocol/json.hpp"

namespace kamerton::contracts::protocol::detail {

/** Source-owned numerical/state, file-format and protocol meanings. */
[[nodiscard]] JsonObject consumed_versions();

/** Used meanings must match; unknown keys refuse, known unused versions are
 * opaque. */
[[nodiscard]] bool consumed_versions_match(const JsonObject &record);

/** Require sorted unique canonical repository-relative generator input names.
 */
void require_source_input_files(const JsonValue &value);

/** Admit current generator/input names and this build's consumed meanings. */
void require_generation_identity(const JsonValue &value);

} // namespace kamerton::contracts::protocol::detail
