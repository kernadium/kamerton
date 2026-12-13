#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "test_expect_support.hpp"

namespace kamerton::test {

[[nodiscard]] inline std::vector<std::byte>
read_bytes(std::string_view path, std::string_view open_error = {}) {
  std::ifstream input(std::string(path), std::ios::binary);
  if (!input.is_open()) {
    throw std::runtime_error(open_error.empty()
                                 ? ("cannot open file: " + std::string(path))
                                 : std::string(open_error));
  }
  const std::vector<char> characters{std::istreambuf_iterator<char>(input),
                                     std::istreambuf_iterator<char>()};
  std::vector<std::byte> result(characters.size());
  std::ranges::transform(characters, result.begin(), [](char value) {
    return static_cast<std::byte>(static_cast<unsigned char>(value));
  });
  return result;
}

/// Create a unique 0700 temporary directory under
/// std::filesystem::temp_directory_path.
[[nodiscard]] inline std::filesystem::path
create_temp_directory(std::string_view prefix) {
  std::string pattern = (std::filesystem::temp_directory_path() /
                         (std::string(prefix) + "-XXXXXX"))
                            .string();
  const auto *created = mkdtemp(pattern.data());
  if (created == nullptr) {
    throw std::runtime_error("cannot create temporary directory");
  }
  return created;
}

/// RAII owner for a unique 0700 temporary directory removed on destruction.
class TemporaryDirectory final {
public:
  explicit TemporaryDirectory(std::string_view prefix)
      : path_(create_temp_directory(prefix)) {}
  TemporaryDirectory(const TemporaryDirectory &) = delete;
  TemporaryDirectory &operator=(const TemporaryDirectory &) = delete;
  TemporaryDirectory(TemporaryDirectory &&) = delete;
  TemporaryDirectory &operator=(TemporaryDirectory &&) = delete;
  ~TemporaryDirectory() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }

  [[nodiscard]] const std::filesystem::path &path() const noexcept {
    return path_;
  }

private:
  std::filesystem::path path_;
};

} // namespace kamerton::test
