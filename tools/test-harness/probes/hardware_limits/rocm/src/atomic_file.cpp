#include "roof_probe/atomic_file.hpp"
#include "publication.hpp"
#include "roof_probe/errors.hpp"

namespace kamerton::roof_probe {
void publish_new_file_atomically(const std::filesystem::path &path,
                                 std::string_view contents,
                                 const PublicationObserver observer) {
  try {
    kamerton::hardware_limits::publish_new_file_atomically(path, contents,
                                                           observer);
  } catch (const kamerton::hardware_limits::PublicationError &error) {
    throw ProbeError(error.what());
  }
}
namespace testing {
void publish_new_file_with_proc_descriptor_link(
    const std::filesystem::path &path, std::string_view contents) {
  try {
    kamerton::hardware_limits::testing::
        publish_new_file_with_proc_descriptor_link(path, contents);
  } catch (const kamerton::hardware_limits::PublicationError &error) {
    throw ProbeError(error.what());
  }
}
} // namespace testing
} // namespace kamerton::roof_probe
