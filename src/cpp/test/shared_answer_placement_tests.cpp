#include "doctest/doctest.h"

#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>

#include "common_selftest_test_support.hpp"
#include "current_golden_test_support.hpp"
#include "kamerton/artifacts/error.hpp"
#include "test_assertion_support.hpp"

namespace {
namespace artifacts = kamerton::artifacts;
namespace wire = kamerton::contracts::protocol::detail;

// One process-wide environment setting is restored before another test may run.
class AnswerPlacementFixture final {
public:
  AnswerPlacementFixture() : directory_("kamerton-answer-placement") {
    if (const auto *value = std::getenv("KAMERTON_ANSWERS_ROOT")) {
      previous_ = value;
    }
    select(std::nullopt);
  }
  AnswerPlacementFixture(const AnswerPlacementFixture &) = delete;
  AnswerPlacementFixture &operator=(const AnswerPlacementFixture &) = delete;
  AnswerPlacementFixture(AnswerPlacementFixture &&) = delete;
  AnswerPlacementFixture &operator=(AnswerPlacementFixture &&) = delete;
  ~AnswerPlacementFixture() {
    if (previous_) {
      static_cast<void>(setenv("KAMERTON_ANSWERS_ROOT", previous_->c_str(), 1));
    } else {
      static_cast<void>(unsetenv("KAMERTON_ANSWERS_ROOT"));
    }
  }
  [[nodiscard]] const std::filesystem::path &root() const noexcept {
    return directory_.path();
  }
  void select(std::optional<std::string> value) const {
    const int status = value
                           ? setenv("KAMERTON_ANSWERS_ROOT", value->c_str(), 1)
                           : unsetenv("KAMERTON_ANSWERS_ROOT");
    if (status != 0) {
      throw std::runtime_error(
          "cannot select authored answer-placement fixture");
    }
  }

private:
  kamerton::test::TemporaryDirectory directory_;
  std::optional<std::string> previous_;
};

TEST_CASE("Should relocate only current answer data when physical placement is "
          "selected") {
  // Given: source and external directories, with usable source data for every
  // refusal.
  const AnswerPlacementFixture fixture;
  const auto source = fixture.root() / "source";
  const auto external = fixture.root() / "answers";
  for (const auto logical : {"docs/evidence/goldens/v1",
                             "docs/evidence/goldens/tolerance-calibration"}) {
    std::filesystem::create_directories(source / logical);
    std::filesystem::create_directories(external / logical);
    // When: the selected physical answer root changes for each current path.
    fixture.select(std::nullopt);
    const auto repository_resolved =
        artifacts::answer_directory(source, logical);
    fixture.select(external.string());
    const auto external_resolved = artifacts::answer_directory(source, logical);
    // Then: the logical identity stays fixed while only the physical root
    // moves.
    CHECK(repository_resolved == source / logical);
    CHECK(external_resolved == external / logical);
  }
  CHECK_FALSE(std::filesystem::exists(external / "spec"));
  for (const auto *invalid : {"", "relative-answers"}) {
    fixture.select(invalid);
    CHECK_THROWS(static_cast<void>(
        artifacts::answer_directory(source, "docs/evidence/goldens/v1")));
  }
  fixture.select((fixture.root() / "missing").string());
  CHECK_THROWS(static_cast<void>(
      artifacts::answer_directory(source, "docs/evidence/goldens/v1")));
  fixture.select(external.string());
  for (const auto *foreign :
       {"docs/evidence/tolerance/retained-answer",
        "spec/assets/tolerance/calibration.json", "../outside"}) {
    CHECK_THROWS_AS(
        static_cast<void>(artifacts::answer_directory(source, foreign)),
        artifacts::ArtifactError);
  }
  const auto linked = fixture.root() / "linked";
  std::filesystem::create_directory_symlink(external, linked);
  fixture.select(linked.string());
  CHECK_THROWS_AS(static_cast<void>(artifacts::answer_directory(
                      source, "docs/evidence/goldens/v1")),
                  artifacts::ArtifactError);
}

TEST_CASE("Should refuse reading relocated answers when a logical suite "
          "locator crosses") {
  // Given: original source-owned selectors and their real separately selected
  // answer data.
  const std::filesystem::path repository{
      KAMERTON_SHARED_RUNNER_TEST_REPOSITORY};
  const auto *configured = std::getenv("KAMERTON_ANSWERS_ROOT");
  const auto answer_root = configured == nullptr
                               ? std::filesystem::canonical(repository)
                               : std::filesystem::path(configured);
  const auto inventory =
      kamerton::common_selftest_test_support::inventory_bytes(repository);
  const auto document = wire::parse_protocol_json(inventory);
  const auto &retained = wire::require_object(
      wire::required(wire::require_object(document, "inventory"),
                     "retained_suite", "inventory"),
      "retained suite");
  const auto &locator = wire::require_object(
      wire::required(retained, "manifest", "suite"), "locator");
  const auto logical_path =
      kamerton::common_selftest_test_support::text(locator, "path");
  std::string inventory_text;
  for (const auto value : inventory) {
    inventory_text.push_back(
        static_cast<char>(std::to_integer<unsigned char>(value)));
  }
  const AnswerPlacementFixture fixture;
  fixture.select(answer_root.string());
  const auto source = fixture.root() / "source";
  const auto directory = source / "tests/conformance/selftest-fixtures";
  std::filesystem::create_directories(directory);
  const auto write_inventory = [&] {
    std::ofstream output(directory / "manifest.json", std::ios::binary);
    if (!(output << inventory_text)) {
      throw std::runtime_error("cannot write owned suite-locator control");
    }
  };
  write_inventory();
  const auto original = kamerton::current_golden_test_support::case_manifest(
      source, "1a", "bf16");
  REQUIRE_FALSE(original.bytes().empty());
  // When: only the logical path crosses; original digest, count and physical
  // CAS bytes stay valid.
  const auto spelling = "\"path\":\"" + logical_path + "\"";
  const auto position = inventory_text.find(spelling);
  REQUIRE(position != std::string::npos);
  inventory_text.replace(position, spelling.size(),
                         "\"path\":\"docs/evidence/goldens/v1/crossed\"");
  write_inventory();
  // Then: reconstructing a physical CAS path cannot silently disregard the
  // crossed declaration.
  CHECK_THROWS_WITH(
      static_cast<void>(kamerton::current_golden_test_support::case_manifest(
          source, "1a", "bf16")),
      "Current golden suite locator differs from its logical CAS path.");
}

} // namespace
