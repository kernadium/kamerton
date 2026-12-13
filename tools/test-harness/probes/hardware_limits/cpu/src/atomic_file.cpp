#include "cpu_roof_probe/atomic_file.hpp"
#include "cpu_roof_probe/errors.hpp"
#include "publication.hpp"

namespace kamerton::cpu_roof_probe {
void publish_new_file_atomically(const std::filesystem::path &path,
                                 std::string_view contents) {
  testing::publish_new_file_atomically_with_observer(path, contents, nullptr);
}
namespace testing {
void publish_new_file_atomically_with_observer(
    const std::filesystem::path &path, std::string_view contents,
    BeforePublishObserver observer) {
  try {
    kamerton::hardware_limits::publish_new_file_atomically(
        path, contents,
        [observer](kamerton::hardware_limits::PublicationStage stage,
                   const std::filesystem::path &destination) {
          if (stage ==
                  kamerton::hardware_limits::PublicationStage::before_link &&
              observer != nullptr) {
            observer(destination);
          }
        });
  } catch (const kamerton::hardware_limits::PublicationError &error) {
    throw ProbeError(error.what());
  }
}
} // namespace testing
} // namespace kamerton::cpu_roof_probe
