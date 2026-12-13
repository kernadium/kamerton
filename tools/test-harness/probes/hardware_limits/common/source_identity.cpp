#include "source_identity.hpp"

#include "common.hpp"
#include "source_identity_build.hpp"

namespace kamerton::hardware_limits {

std::string_view configured_source_identity() {
  if (!build::source_committed) {
    throw ProbeError("native probe build inputs are not authenticated");
  }
  return build::source_json;
}

} // namespace kamerton::hardware_limits
