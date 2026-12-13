#pragma once
#include <cstdint>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string_view>

namespace kamerton::hardware_limits {
using PublicationError = std::runtime_error;
struct PublicationDirectory final {
  std::filesystem::path requested;
  bool is_directory;
};
[[nodiscard]] PublicationDirectory
inspect_publication_directory(const std::filesystem::path &path);
void synchronize_directory(const std::filesystem::path &path);
enum class PublicationStage : std::uint8_t {
  file_synchronized,
  before_link,
  linked_before_directory_sync,
  directory_synchronized,
};
using PublicationObserver =
    std::function<void(PublicationStage, const std::filesystem::path &)>;
void publish_new_file_atomically(const std::filesystem::path &destination,
                                 std::string_view contents,
                                 const PublicationObserver &observer = {});
namespace testing {
void publish_new_file_with_proc_descriptor_link(
    const std::filesystem::path &destination, std::string_view contents);
}
} // namespace kamerton::hardware_limits
