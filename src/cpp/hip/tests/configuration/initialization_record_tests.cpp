#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "../../../test/current_golden_test_support.hpp"
#include "configuration_test_support.hpp"
#include "kamerton/configuration/initialization.hpp"
#include "kamerton/cryptography/sha256.hpp"

// Authentication of the ordinary initialization record: every refusal of
// parse_initialization_record, each reached by one mutation of the golden
// v1 record re-authenticated at its own identity, and the
// writer's escaping of every JSON control character in a reference path.
// Fixtures are ordinary literals with doubled backslashes.

using namespace kamerton::configuration::configuration_test_support;

namespace {

std::vector<std::byte> golden_record() {
  namespace fixture = kamerton::current_golden_test_support;
  const auto manifest = fixture::case_manifest(".", "2a", "fp32");
  const auto record =
      fixture::case_artifact(".", manifest, "initialization_record");
  return {record.bytes().begin(), record.bytes().end()};
}

[[nodiscard]] configuration::AuthenticatedInitializationRecord
admit_record(const std::vector<std::byte> &record) {
  return configuration::parse_initialization_record(
      record, record.size(), kamerton::cryptography::sha256_hex(record));
}

std::string member(std::string_view name, std::string_view value) {
  return "\"" + std::string(name) + "\":\"" + std::string(value) + "\"";
}

/** One golden-record mutation and the exact refusal it must produce. */
struct RecordMutation final {
  std::string_view name;
  std::string before;
  std::string after;
  std::string_view message;
};

constexpr std::string_view identity_changed_message =
    "initialization_record contract or initializer identity changed";
constexpr std::string_view invalid_reference_role_message =
    "initialization_record has an invalid tensor reference role or identity";
constexpr std::string_view invalid_parameter_seed_message =
    "initialization_record has an invalid parameter_seed";

const std::array<RecordMutation, 13U> record_mutations{{
    {.name = "missing_field",
     .before = ",\"initializer_algorithm_id\":\"h_fanin_d1_v1\"",
     .after = "",
     .message = "initialization_record has unknown or missing fields"},
    {.name = "contract_changed",
     .before = "\"kamerton:initialization:1.0\"",
     .after = "\"kamerton:initialization:0.9\"",
     .message = identity_changed_message},
    {.name = "initializer_changed",
     .before = "\"initializer_algorithm_id\":\"h_fanin_d1_v1\"",
     .after = "\"initializer_algorithm_id\":\"h_fanin_d1_v2\"",
     .message = identity_changed_message},
    {.name = "initialization_version_changed",
     .before = "\"initialization\":\"h_fanin_d1_v1\"",
     .after = "\"initialization\":\"h_fanin_d1_v2\"",
     .message = "initialization_record semantic version changed"},
    {.name = "unknown_spec_meaning",
     .before = "\"parameter_roles\":",
     .after = "\"unknown_meaning\":",
     .message = "initialization_record semantic version map keys changed"},
    {.name = "version_not_a_string",
     .before = "\"initialization\":\"h_fanin_d1_v1\"",
     .after = "\"initialization\":1",
     .message = "initialization_record requires exact string fields"},
    {.name = "spec_meaning_missing",
     .before =
         ",\"parameter_roles\":\"residual_swiglu_mlp_parameter_roles_v1\"",
     .after = "",
     .message = "initialization_record semantic version map keys changed"},
    {.name = "reference_contract_changed",
     .before = "\"contract_id\":\"kamerton:tensorpack:1.0\",\"media_type\":"
               "\"application/"
               "vnd.kamerton.tensorpack.v1\",\"name\":\"initial_parameters\"",
     .after = "\"contract_id\":\"kamerton:tensorpack:0.9\",\"media_type\":"
              "\"application/"
              "vnd.kamerton.tensorpack.v1\",\"name\":\"initial_parameters\"",
     .message = invalid_reference_role_message},
    {.name = "reference_media_changed",
     .before = "\"contract_id\":\"kamerton:tensorpack:1.0\",\"media_type\":"
               "\"application/"
               "vnd.kamerton.tensorpack.v1\",\"name\":\"initial_parameters\"",
     .after = "\"contract_id\":\"kamerton:tensorpack:1.0\",\"media_type\":"
              "\"application/"
              "vnd.kamerton.tensorpack.v2\",\"name\":\"initial_parameters\"",
     .message = invalid_reference_role_message},
    {.name = "reference_name_swapped",
     .before = "\"name\":\"initial_parameters\"",
     .after = "\"name\":\"initial_optimizer_state_tensorpack\"",
     .message = invalid_reference_role_message},
    {.name = "seed_short",
     .before = "\"0x0000000000000123\"",
     .after = "\"0x123\"",
     .message = invalid_parameter_seed_message},
    {.name = "seed_uppercase",
     .before = "\"0x0000000000000123\"",
     .after = "\"0x00000000000001AB\"",
     .message = invalid_parameter_seed_message},
    {.name = "seed_prefix",
     .before = "\"0x0000000000000123\"",
     .after = "\"0X0000000000000123\"",
     .message = invalid_parameter_seed_message},
}};

std::string uppercase_digest(std::string value) {
  std::ranges::transform(value, value.begin(), [](char digit) {
    return digit >= 'a' && digit <= 'f' ? static_cast<char>(digit - 'a' + 'A')
                                        : digit;
  });
  return value;
}

std::array<RecordMutation, 9U> runtime_mutations(
    const configuration::AuthenticatedInitializationRecord &record) {
  const auto &reference = record.parameter_tensorpack();
  const auto model = member("model_sha256", record.model_sha256());
  const auto byte_count = std::to_string(reference.byte_count());
  const auto count = member("byte_count", byte_count);
  const auto path = member("path", reference.path());
  constexpr std::string_view invalid_reference =
      "initialization_record has an invalid TensorPack reference";
  constexpr std::string_view invalid_lineage =
      "initialization_record has an invalid lineage identity or reference role";
  return {{
      {.name = "model_not_a_string",
       .before = model,
       .after = "\"model_sha256\":1",
       .message = "initialization_record requires exact string fields"},
      {.name = "byte_count_leading_zero",
       .before = count,
       .after = member("byte_count", "0" + byte_count),
       .message = "initialization_record has noncanonical byte_count"},
      {.name = "byte_count_not_a_number",
       .before = count,
       .after = member("byte_count", "x" + byte_count),
       .message = "initialization_record has noncanonical byte_count"},
      {.name = "zero_byte_count",
       .before = count,
       .after = member("byte_count", "0"),
       .message = invalid_reference},
      {.name = "reference_digest_invalid",
       .before = member("sha256", reference.sha256()),
       .after = member("sha256", uppercase_digest(reference.sha256())),
       .message = invalid_reference},
      {.name = "empty_path",
       .before = path,
       .after = member("path", ""),
       .message = invalid_reference},
      {.name = "nul_in_path",
       .before = path,
       .after = member("path", "a\\u0000b"),
       .message = invalid_reference},
      {.name = "model_digest_short",
       .before = model,
       .after = member("model_sha256", record.model_sha256().substr(1U)),
       .message = invalid_lineage},
      {.name = "generation_digest_invalid",
       .before =
           member("parameter_generation_id", record.parameter_generation_id()),
       .after = member("parameter_generation_id", "abc"),
       .message = invalid_lineage},
  }};
}

void check_mutation(const std::vector<std::byte> &golden,
                    const RecordMutation &mutation) {
  CAPTURE(mutation.name);
  const auto mutated = replace_once(golden, mutation.before, mutation.after);
  expect_configuration_error_message(
      [&mutated] { static_cast<void>(admit_record(mutated)); },
      mutation.message, "a mutated initialization record was admitted");
}

TEST_CASE("Should refuse an initialization record when one field breaks its "
          "contract") {
  const auto golden = golden_record();
  static_cast<void>(admit_record(golden));
  for (const auto &mutation : record_mutations) {
    // Given: the golden record with one field mutated, authenticated at its
    // own identity.
    // When: the admission helper reads the mutated record.
    // Then: authentication refuses it with that field's message.
    check_mutation(golden, mutation);
  }
  // Given: current runtime lineage and reference identities, never a pinned
  // golden digest or payload size.
  for (const auto &mutation : runtime_mutations(admit_record(golden))) {
    // When: each current field is made invalid independently.
    // Then: the same field-specific refusal controls still fire.
    check_mutation(golden, mutation);
  }
}

TEST_CASE("Should refuse an initialization record when its identity claim "
          "does not authenticate the bytes") {
  // Given: the golden record and four identity claims that do not match it.
  const auto golden = golden_record();
  const std::string digest = kamerton::cryptography::sha256_hex(golden);
  const std::vector<std::byte> empty;
  // When: initialization admission authenticates each size and digest claim.
  // Then: every mismatch refuses before parsing.
  for (const auto &[bytes_claimed, size_claimed, digest_claimed] : std::array<
           std::tuple<const std::vector<std::byte> *, std::size_t, std::string>,
           4U>{{{&empty, 0U, digest},
                {&golden, golden.size() + 1U, digest},
                {&golden, golden.size(), std::string(64U, '0')},
                {&golden, golden.size(), "not-a-digest"}}}) {
    expect_configuration_error_message(
        [&] {
          static_cast<void>(configuration::parse_initialization_record(
              *bytes_claimed, size_claimed, digest_claimed));
        },
        "initialization_record did not authenticate",
        "an unauthenticated initialization record was admitted");
  }
}

TEST_CASE("Should reproduce escaped path bytes when a reference path holds "
          "JSON control characters") {
  // Given: the golden record whose parameter path uses every short escape and
  // one Unicode control escape.
  const auto golden = golden_record();
  const auto source = admit_record(golden);
  const auto escaped = replace_once(
      golden, member("path", source.parameter_tensorpack().path()),
      "\"path\":\"" + std::string("a\\\"b\\\\c\\bd\\te\\nf\\fg\\rh\\u0001i") +
          "\"");
  // When: the record authenticates and is written back.
  const auto record = admit_record(escaped);
  // Then: the path is decoded and the writer reproduces the exact bytes.
  expect(record.parameter_tensorpack().path() == std::string("a\"b\\c\x08"
                                                             "d\x09"
                                                             "e\x0a"
                                                             "f\x0c"
                                                             "g\x0d"
                                                             "h\x01"
                                                             "i"),
         "escaped reference path decoded differently");
  expect(record.canonical_bytes() == escaped,
         "the record writer changed escaped path bytes");
}

} // namespace
