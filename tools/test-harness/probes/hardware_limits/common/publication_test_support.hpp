#pragma once

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace kamerton::hardware_limits::testing {

inline void require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

// Shared publication and content-addressed storage test fixture helpers.
class TemporaryDirectory final {
public:
  TemporaryDirectory() {
    std::string pattern = (std::filesystem::temp_directory_path() /
                           "kamerton-roof-publication-XXXXXX")
                              .string();
    const char *created = ::mkdtemp(pattern.data());
    if (created == nullptr) {
      throw std::runtime_error(
          "cannot create unique publication-test directory");
    }
    path_ = created;
  }
  ~TemporaryDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }
  TemporaryDirectory(const TemporaryDirectory &) = delete;
  TemporaryDirectory &operator=(const TemporaryDirectory &) = delete;
  [[nodiscard]] const std::filesystem::path &path() const noexcept {
    return path_;
  }

private:
  std::filesystem::path path_;
};

[[nodiscard]] inline std::string read_text(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(input),
                     std::istreambuf_iterator<char>());
}

inline void write_text(const std::filesystem::path &path,
                       std::string_view contents) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output.write(contents.data(), static_cast<std::streamsize>(contents.size()));
  require(static_cast<bool>(output), "publication/CAS fixture write failed");
}

// The two narrow report adapters exercise the same create-once invariant.
template <typename Publish>
inline void require_create_once_collision(const std::filesystem::path &report,
                                          const std::string &retained,
                                          Publish publish) {
  bool collision_rejected = false;
  try {
    publish();
  } catch (const std::runtime_error &) {
    collision_rejected = true;
  }
  require(collision_rejected, "existing report must reject replacement");
  require(read_text(report) == retained, "collision changed retained evidence");
  require(!std::filesystem::exists(report.string() + ".tmp"),
          "publication must not retain a named temporary link");
}

// Both adapters must publish via unnamed inodes without clobbering an
// unrelated ".tmp" sibling owned by another writer.
class UnrelatedTemporaryFixture final {
public:
  UnrelatedTemporaryFixture(std::string_view report_name,
                            std::string_view sentinel)
      : report_(directory_.path() / report_name),
        temporary_(report_.string() + ".tmp"), sentinel_(sentinel) {
    write_text(temporary_, sentinel_);
  }

  [[nodiscard]] const std::filesystem::path &report() const noexcept {
    return report_;
  }

  void require_preserved() const {
    require(std::filesystem::is_regular_file(report_),
            "unnamed temporary inode did not publish report");
    require(read_text(temporary_) == sentinel_,
            "publication changed unrelated temporary bytes");
  }

private:
  TemporaryDirectory directory_;
  std::filesystem::path report_;
  std::filesystem::path temporary_;
  std::string sentinel_;
};

struct SymlinkTraversalFixture final {
  std::filesystem::path repository;
  std::filesystem::path outside_evidence;
  std::filesystem::path existing_traversal;
  std::filesystem::path missing_traversal;
};

[[nodiscard]] inline SymlinkTraversalFixture
prepare_symlink_traversal_fixture(const std::filesystem::path &root) {
  const std::filesystem::path repository = root / "repository";
  const std::filesystem::path outside = root / "outside";
  const std::filesystem::path outside_sub = outside / "sub";
  const std::filesystem::path outside_evidence = outside / "evidence";
  std::filesystem::create_directories(repository / "evidence");
  std::filesystem::create_directories(outside_sub);
  std::filesystem::create_directories(outside_evidence);
  std::filesystem::create_directory_symlink(outside_sub, repository / "link");
  std::filesystem::create_directory_symlink(outside,
                                            repository / "link_missing");
  return {
      .repository = repository,
      .outside_evidence = outside_evidence,
      .existing_traversal = repository / "link" / ".." / "evidence",
      .missing_traversal = repository / "link_missing" / ".." / "evidence",
  };
}

template <typename Error, typename Operation>
[[nodiscard]] inline std::string capture_error_message(Operation &&operation) {
  try {
    static_cast<void>(std::forward<Operation>(operation)());
  } catch (const Error &error) {
    return error.what();
  }
  return {};
}

template <typename Error, typename Parse>
[[nodiscard]] inline std::string
capture_command_line_error(Parse &&parse,
                           std::initializer_list<const char *> arguments) {
  const std::vector<const char *> argv(arguments);
  return capture_error_message<Error>([&] {
    static_cast<void>(
        std::forward<Parse>(parse)(static_cast<int>(argv.size()), argv.data()));
  });
}

// Both adapters reject corrupted content-addressed evidence and symlinked
// evidence roots before publishing any report.
template <typename Error, typename Operation>
inline void require_throws_error(Operation &&operation,
                                 std::string_view message) {
  bool rejected = false;
  try {
    static_cast<void>(std::forward<Operation>(operation)());
  } catch (const Error &) {
    rejected = true;
  }
  require(rejected, message);
}
} // namespace kamerton::hardware_limits::testing
