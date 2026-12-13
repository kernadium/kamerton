#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "configuration_test_support.hpp"
#include "kamerton/configuration/optimizer_state_compatibility.hpp"

// The closed optimizer-state compatibility record: its authenticated
// parse refuses every digest, field-set, value and canonical-byte defect
// with the exact field it names, and first_difference names the first
// differing projection field.

namespace {
using namespace kamerton::configuration::configuration_test_support;

/** The twelve record fields as raw JSON values, in canonical order. */
struct Record final {
  std::string beta_one = "0.5";
  std::string beta_two = "0.75";
  std::string semantics = R"("cohort_bias_correction_freeze_reset_v1")";
  std::string master = R"("fp32")";
  std::string model = R"(")" + std::string(64U, 'a') + R"(")";
  std::string algorithm = R"("adamw_with_cohort_products_v1")";
  std::string codec = R"("fp32_moment_tensors_v1")";
  std::string encoding = R"("optimizer_state_tensorpack_and_ledger_v1")";
  std::string variant = R"("adamw32")";
  std::string layout = R"("residual_swiglu_mlp_update_cohorts_v1")";
  std::string roles = R"("residual_swiglu_mlp_parameter_roles_v1")";
  std::string projection = R"("optimizer_state_compatibility_sha256")";
};

[[nodiscard]] std::string record_json(const Record &record) {
  return R"({"beta_one":)" + record.beta_one + R"(,"beta_two":)" +
         record.beta_two + R"(,"bias_correction_freeze_reset_semantics_id":)" +
         record.semantics + R"(,"master_dtype":)" + record.master +
         R"(,"model_sha256":)" + record.model +
         R"(,"optimizer_algorithm_id":)" + record.algorithm +
         R"(,"optimizer_state_codec_id":)" + record.codec +
         R"(,"optimizer_state_encoding_id":)" + record.encoding +
         R"(,"optimizer_variant":)" + record.variant +
         R"(,"parameter_cohort_layout_id":)" + record.layout +
         R"(,"parameter_role_assignment_id":)" + record.roles +
         R"(,"projection_name":)" + record.projection + "}";
}

[[nodiscard]] configuration::OptimizerStateCompatibility
parsed(const std::vector<std::byte> &payload) {
  return configuration::parse_optimizer_state_compatibility(
      payload, kamerton::cryptography::sha256_hex(payload));
}

[[nodiscard]] configuration::OptimizerStateCompatibility
parsed(const Record &record) {
  return parsed(bytes(record_json(record)));
}

[[nodiscard]] Record hybrid() {
  Record record;
  record.variant = R"("hybrid_blockwise_adamw8bit")";
  record.codec = R"("dynamic_blockwise_q8_moment_tensors_v1")";
  return record;
}

[[nodiscard]] std::string refusal(std::string_view field) {
  return "optimizer_state_compatibility." + std::string(field) + " is invalid";
}

TEST_CASE("Should admit both closed compatibility records exactly when "
          "their bytes are canonical and authenticated") {
  // Given: the canonical AdamW32 and hybrid 8-bit records.
  for (const auto &record : {Record{}, hybrid()}) {
    const auto payload = bytes(record_json(record));
    CAPTURE(record.variant);
    // When: each is parsed against its own digest.
    const auto compatibility = parsed(payload);
    // Then: every projected value and the canonical bytes are retained.
    CHECK(compatibility.canonical_bytes() == payload);
    CHECK(compatibility.sha256() ==
          kamerton::cryptography::sha256_hex(payload));
    CHECK(compatibility.model_sha256() == std::string(64U, 'a'));
    CHECK(compatibility.master_data_type() ==
          configuration::NumericDataType::fp32);
    CHECK(compatibility.beta_one() == 0.5F);
    CHECK(compatibility.beta_two() == 0.75F);
  }
  CHECK(parsed(hybrid()).optimizer_variant() ==
        configuration::OptimizerVariant::hybrid_blockwise_adamw8bit);
}

TEST_CASE("Should refuse an unsupported q8 codec version before state decoding "
          "when its record has an authentic digest") {
  // Given: an authenticated record naming an unsupported codec version, with no
  // state decoder input.
  auto unsupported = hybrid();
  unsupported.codec = R"("dynamic_blockwise_q8_moment_tensors_v2")";
  // When: the production operation below consumes the stated input.
  // Then: identity admission refuses the codec field before any decode.
  expect_configuration_error_message(
      [&] { static_cast<void>(parsed(unsupported)); },
      refusal("optimizer_state_codec_id"), "unsupported q8 codec was admitted");
  // Given: the independently constructed input above.
  // When: active q8 and FP32 records traverse the same parser.
  // Then: their exact active identities remain canonical.
  CHECK(parsed(hybrid()).canonical_bytes() == bytes(record_json(hybrid())));
  CHECK(parsed(Record{}).canonical_bytes() == bytes(record_json(Record{})));
}

TEST_CASE(
    "Should refuse compatibility bytes whose digest does not authenticate them "
    "when given the canonical record and digests malformed in each character "
    "class, of another length, or of other bytes") {
  // Given: the canonical record and digests malformed in each character
  // class, of another length, or of other bytes.
  const auto payload = bytes(record_json(Record{}));
  const std::string valid = kamerton::cryptography::sha256_hex(payload);
  std::vector<std::pair<std::vector<std::byte>, std::string>> cases{
      {{}, kamerton::cryptography::sha256_hex(std::vector<std::byte>{})},
      {std::vector<std::byte>(
           configuration::OptimizerStateCompatibility::maximum_byte_count + 1U,
           std::byte{'x'}),
       valid},
      {payload, valid.substr(1U)},
      {payload, std::string(64U, 'f').replace(0U, 1U, "g")},
      {payload, std::string(64U, 'f').replace(0U, 1U, "A")},
      {payload, std::string(64U, 'f').replace(0U, 1U, "/")},
      {payload, std::string(64U, 'f').replace(0U, 1U, ":")},
      {payload, std::string(64U, 'f').replace(0U, 1U, "`")},
      {payload, std::string(64U, 'f')},
  };
  // When: compatibility admission authenticates each supplied digest.
  // Then: every one is refused as a digest defect.
  for (const auto &[bytes_case, digest] : cases) {
    CAPTURE(digest);
    CAPTURE(bytes_case.size());
    expect_configuration_error_message(
        [&] {
          static_cast<void>(configuration::parse_optimizer_state_compatibility(
              bytes_case, digest));
        },
        refusal("sha256"), "compatibility digest refusal changed");
  }
}

TEST_CASE("Should refuse a compatibility record naming the field of its first "
          "structural, identity or value defect when given single-field "
          "defects of the canonical record") {
  // Given: single-field defects of the canonical record.
  const auto set_field = [](std::string Record::*member_ptr, std::string value,
                            std::string_view field) {
    Record record;
    record.*member_ptr = std::move(value);
    return std::pair<std::string, std::string_view>{record_json(record), field};
  };
  auto hybrid_mismatch = hybrid();
  hybrid_mismatch.codec = R"("fp32_moment_tensors_v1")";
  const std::array<std::pair<std::string, std::string_view>, 25U> cases{{
      {"[]", "fields"},
      {R"({"beta_one":0.5})", "fields"},
      set_field(&Record::semantics, R"("other")",
                "bias_correction_freeze_reset_semantics_id"),
      set_field(&Record::master, R"("bf16")", "master_dtype"),
      set_field(&Record::master, "7", "master_dtype"),
      set_field(&Record::model, R"("abc")", "model_sha256"),
      set_field(&Record::model, R"(")" + std::string(64U, 'A') + R"(")",
                "model_sha256"),
      set_field(&Record::algorithm, R"("adam")", "optimizer_algorithm_id"),
      set_field(&Record::encoding, R"("other")", "optimizer_state_encoding_id"),
      set_field(&Record::variant, R"("adamw16")", "optimizer_variant"),
      set_field(&Record::variant, "null", "optimizer_variant"),
      set_field(&Record::codec, R"("dynamic_blockwise_q8_moment_tensors_v1")",
                "optimizer_state_codec_id"),
      {record_json(hybrid_mismatch), "optimizer_state_codec_id"},
      set_field(&Record::layout, R"("other")", "parameter_cohort_layout_id"),
      set_field(&Record::roles, R"("other")", "parameter_role_assignment_id"),
      set_field(&Record::projection, R"("other")", "projection_name"),
      set_field(&Record::beta_one, R"("0.5")", "beta_one"),
      set_field(&Record::beta_one, "1", "beta_one"),
      set_field(&Record::beta_one, "-0.5", "beta_one"),
      set_field(&Record::beta_one, "1e+39", "beta_one"),
      set_field(&Record::beta_two, "1.5", "beta_two"),
      set_field(&Record::beta_two, "true", "beta_two"),
      set_field(&Record::beta_one, "0.1", "canonical_bytes"),
      set_field(&Record::beta_two, "0.75000001", "canonical_bytes"),
      set_field(&Record::beta_one, "0", "admitted"),
  }};
  // When: compatibility admission parses each single-field defect.
  for (const auto &[text, field] : cases) {
    CAPTURE(text);
    if (field == "admitted") {
      // Then: each is refused naming its field; the zero beta is admitted.
      CHECK(parsed(bytes(text)).beta_one() == 0.0F);
      continue;
    }
    expect_configuration_error_message(
        [&] { static_cast<void>(parsed(bytes(text))); }, refusal(field),
        "compatibility field refusal changed");
  }
}

TEST_CASE("Should name the first differing projection field when two "
          "compatibility records are compared") {
  // Given: the canonical record and one record per differing field.
  const auto base = parsed(Record{});
  const auto with = [](auto edit) {
    Record record;
    edit(record);
    return parsed(record);
  };
  const std::array<std::pair<configuration::OptimizerStateCompatibility,
                             std::optional<std::string_view>>,
                   5U>
      cases{{
          {parsed(Record{}), std::nullopt},
          {with([](Record &record) {
             record.model = R"(")" + std::string(64U, 'b') + R"(")";
           }),
           "model_sha256"},
          {parsed(hybrid()), "optimizer_variant"},
          {with([](Record &record) { record.beta_one = "0.25"; }), "beta_one"},
          {with([](Record &record) { record.beta_two = "0.5"; }), "beta_two"},
      }};
  // When: value_or exercises the stated case inputs.
  for (const auto &[other, expected] : cases) {
    CAPTURE(expected.value_or("none"));
    // Then: first_difference names exactly the changed field, both ways.
    CHECK(base.first_difference(other) == expected);
    CHECK(other.first_difference(base) == expected);
  }
}

TEST_CASE("Should refuse the live compatibility projection when a "
          "configuration selects no optimizer") {
  // Given: an admitted graph-only configuration.
  const auto graph_only =
      support::admit_payload(support::tiny_payload(true, 1U));
  // When: expect_configuration_error_message exercises the stated case inputs.
  // Then: the projection names its missing optimizer variant.
  expect_configuration_error_message(
      [&] {
        static_cast<void>(
            configuration::optimizer_state_compatibility(graph_only));
      },
      refusal("optimizer_variant"), "graph-only projection was admitted");
}

} // namespace
