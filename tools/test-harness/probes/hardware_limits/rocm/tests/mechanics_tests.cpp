#include "common.hpp"
#include "doctest/doctest.h"
#include "publication.hpp"
#include "publication_test_support.hpp"
#include "roof_probe/statistics.hpp"
#include <charconv>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>
namespace kamerton::roof_probe {
namespace {
using hardware_limits::ProbeError;
using hardware_limits::PublicationStage;
using hardware_limits::testing::read_text;
using hardware_limits::testing::TemporaryDirectory;

TEST_CASE(
    "Should follow only the actual process executable when authenticating "
    "evidence") {
  // Given: nonempty regular evidence and the explicit proc executable
  // exception.
  TemporaryDirectory directory;
  const auto source = directory.path() / "evidence";
  hardware_limits::testing::write_text(source, "evidence");
  REQUIRE(hardware_limits::authenticate_file(source).contents == "evidence");
  // When: authentication receives ordinary and proc/self/exe follow requests.
  // Then: arbitrary follow requests fire the guard; proc/self/exe admits.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(hardware_limits::authenticate_file(source, true)),
      "only /proc/self/exe may follow a final evidence symlink", ProbeError);
  CHECK(hardware_limits::authenticate_file("/proc/self/exe", true).byte_count >
        0);
}

TEST_CASE("Should reject an empty authenticated file when its byte count "
          "precludes evidence") {
  // Given: a visible regular empty file, not a missing-file/open failure.
  TemporaryDirectory directory;
  const auto source = directory.path() / "empty";
  hardware_limits::testing::write_text(source, "");
  // When: authentication consumes the empty file and its nonempty replacement.
  // Then: the actual byte-count guard fires, and the nonempty control admits.
  CHECK_THROWS_WITH_AS(
      static_cast<void>(hardware_limits::authenticate_file(source)),
      "diagnostic evidence has an unsupported byte count", ProbeError);
  hardware_limits::testing::write_text(source, "nonempty");
  CHECK(hardware_limits::authenticate_file(source).contents == "nonempty");
}

TEST_CASE("Should preserve durable report when post-commit observation fails") {
  // Given: a fully synchronized report and an observer failing after commit.
  TemporaryDirectory directory;
  const auto report = directory.path() / "durable.json";
  // When: the post-commit observer throws.
  CHECK_THROWS_AS(
      kamerton::hardware_limits::publish_new_file_atomically(
          report, "durable",
          [](const PublicationStage stage, const std::filesystem::path &) {
            if (stage == PublicationStage::directory_synchronized) {
              throw ProbeError("post-commit observer failure");
            }
          }),
      std::runtime_error);
  // Then: the durable bytes remain despite the reported observer error.
  CHECK(read_text(report) == "durable");
}

TEST_CASE("Should preserve durable report when its final inode close fails") {
  // Given: an observer closes exactly the now-durable output inode descriptor.
  TemporaryDirectory directory;
  const auto report = directory.path() / "close-failure.json";
  bool descriptor_closed = false;
  // When: production reaches its final close with that descriptor invalidated.
  CHECK_THROWS_AS(
      kamerton::hardware_limits::publish_new_file_atomically(
          report, "retained",
          [&](const PublicationStage stage,
              const std::filesystem::path &destination) {
            if (stage != PublicationStage::directory_synchronized) {
              return;
            }
            struct stat published{};
            REQUIRE(::stat(destination.c_str(), &published) == 0);
            for (const auto &entry :
                 std::filesystem::directory_iterator("/proc/self/fd")) {
              const auto text = entry.path().filename().string();
              int descriptor = -1;
              const auto parsed = std::from_chars(
                  text.data(), text.data() + text.size(), descriptor);
              struct stat opened{};
              if (parsed.ec == std::errc{} &&
                  parsed.ptr == text.data() + text.size() &&
                  ::fstat(descriptor, &opened) == 0 &&
                  opened.st_dev == published.st_dev &&
                  opened.st_ino == published.st_ino) {
                REQUIRE(::close(descriptor) == 0);
                descriptor_closed = true;
                break;
              }
            }
          }),
      std::runtime_error);
  // Then: the exact close-failure control fired without deleting durable bytes.
  CHECK(descriptor_closed);
  CHECK(read_text(report) == "retained");
}

TEST_CASE("Should reject evidence identities when paths escape or sessions "
          "violate their grammar") {
  // Given: unsafe root/traversal paths and mismatched portable session grammar.
  // When: shared mechanics validate each unsafe identity and valid control.
  // Then: they reject violations while admitting the nested path and session.
  CHECK_FALSE(kamerton::hardware_limits::is_repository_confined("."));
  CHECK_FALSE(kamerton::hardware_limits::is_repository_confined("a/../b"));
  CHECK_FALSE(kamerton::hardware_limits::is_repository_confined("/a"));
  CHECK(kamerton::hardware_limits::is_repository_confined("a/b"));
  CHECK(kamerton::hardware_limits::valid_session_id("a-b.0_1"));
  CHECK_FALSE(kamerton::hardware_limits::valid_session_id(".hidden"));
  CHECK_FALSE(kamerton::hardware_limits::valid_session_id("a:b"));
  CHECK_FALSE(
      kamerton::hardware_limits::valid_session_id(std::string(129, 'a')));
}

TEST_CASE("Should enforce the disjoint cache floor when extents meet its "
          "boundary or overflow") {
  using kamerton::hardware_limits::disjoint_cache_floor_satisfied;
  // Given: independently chosen four-cache total working-set boundary.
  // When: the floor guard checks the boundary and invalid cache extents.
  // Then: exact boundary admits; a byte less, absent or overflowing cache
  // refuses.
  CHECK(disjoint_cache_floor_satisfied(2048, 1024));
  CHECK_FALSE(disjoint_cache_floor_satisfied(2047, 1024));
  CHECK_FALSE(disjoint_cache_floor_satisfied(2048, 0));
  CHECK_FALSE(disjoint_cache_floor_satisfied(
      std::numeric_limits<std::uint64_t>::max(),
      std::numeric_limits<std::uint64_t>::max()));
}

TEST_CASE("Should reject nonfinite binding text when rendering actual binary64 "
          "constants") {
  // Given: a reversible finite constant and a nonfinite control.
  // When: the binding renderer receives finite and infinite binary64 values.
  // Then: it renders the actual finite value and refuses infinity.
  CHECK(hardware_limits::round_trip_floating_text(1.5) == "1.5");
  CHECK_THROWS_AS(static_cast<void>(hardware_limits::round_trip_floating_text(
                      std::numeric_limits<double>::infinity())),
                  ProbeError);
}

TEST_CASE("Should refuse non-positive host monotonic raw durations when "
          "computing synchronized elapsed time") {
  // Given: positive, equal, and reversed CLOCK_MONOTONIC_RAW readings.
  // When: elapsed host time through stream completion is derived.
  // Then: positive elapsed nanoseconds are returned; zero and reversed throw.
  CHECK(elapsed_monotonic_raw_nanoseconds(100, 350) == 250);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(elapsed_monotonic_raw_nanoseconds(250, 250)),
      "host monotonic raw clock produced a non-positive duration", ProbeError);
  CHECK_THROWS_WITH_AS(
      static_cast<void>(elapsed_monotonic_raw_nanoseconds(251, 250)),
      "host monotonic raw clock produced a non-positive duration", ProbeError);
}
} // namespace
} // namespace kamerton::roof_probe
