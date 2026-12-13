#include "kamerton/configuration/optimizer_state_compatibility.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <utility>

#include "kamerton/configuration/detail/json.hpp"
#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::configuration {
namespace {

constexpr std::array<std::string_view, 12U> fields{
    "beta_one",
    "beta_two",
    "bias_correction_freeze_reset_semantics_id",
    "master_dtype",
    "model_sha256",
    "optimizer_algorithm_id",
    "optimizer_state_codec_id",
    "optimizer_state_encoding_id",
    "optimizer_variant",
    "parameter_cohort_layout_id",
    "parameter_role_assignment_id",
    "projection_name",
};

[[noreturn]] void refuse(std::string_view field) {
  throw ConfigurationError("optimizer_state_compatibility." +
                           std::string(field) + " is invalid");
}

[[nodiscard]] std::string_view codec(OptimizerVariant variant) {
  return variant == OptimizerVariant::adamw32
             ? "fp32_moment_tensors_v1"
             : "dynamic_blockwise_q8_moment_tensors_v1";
}

[[nodiscard]] bool digest_is_valid(std::string_view value) {
  return cryptography::is_lowercase_sha256(value);
}

[[nodiscard]] const std::string &text(const detail::JsonObject &record,
                                      std::size_t index) {
  const auto *value = std::get_if<std::string>(&record.values[index].storage);
  if (value == nullptr) {
    refuse(fields[index]);
  }
  return *value;
}

void require_text(const detail::JsonObject &record, std::size_t index,
                  std::string_view expected) {
  if (text(record, index) != expected) {
    refuse(fields[index]);
  }
}

[[nodiscard]] float beta(const detail::JsonObject &record, std::size_t index) {
  const auto *value =
      std::get_if<detail::JsonNumber>(&record.values[index].storage);
  if (value == nullptr) {
    refuse(fields[index]);
  }
  const float result = static_cast<float>(value->value);
  if (!std::isfinite(result) || result < 0.0F || result >= 1.0F ||
      std::signbit(result)) {
    refuse(fields[index]);
  }
  return result;
}

} // namespace

OptimizerStateCompatibility::OptimizerStateCompatibility(
    std::string model_sha256, OptimizerVariant optimizer_variant,
    float beta_one, NumericDataType master_data_type, float beta_two)
    : model_sha256_(std::move(model_sha256)),
      optimizer_variant_(optimizer_variant),
      master_data_type_(master_data_type), beta_one_(beta_one),
      beta_two_(beta_two) {}

std::vector<std::byte> OptimizerStateCompatibility::canonical_bytes() const {
  std::string value = "{\"beta_one\":" + detail::format_canonical_number(
                                             static_cast<double>(beta_one_));
  value += ",\"beta_two\":" +
           detail::format_canonical_number(static_cast<double>(beta_two_));
  value += ",\"bias_correction_freeze_reset_semantics_id\":\"cohort_bias_"
           "correction_freeze_reset_v1\",\"master_dtype\":\"";
  value += identifier(master_data_type_);
  value += "\",\"model_sha256\":\"" + model_sha256_;
  value += "\",\"optimizer_algorithm_id\":\"adamw_with_cohort_products_v1\","
           "\"optimizer_state_codec_id\":\"";
  value += codec(optimizer_variant_);
  value += "\",\"optimizer_state_encoding_id\":\"optimizer_state_tensorpack_"
           "and_ledger_v1\",\"optimizer_variant\":\"";
  value += identifier(optimizer_variant_);
  value += "\",\"parameter_cohort_layout_id\":\"residual_swiglu_mlp_update_"
           "cohorts_v1\",\"parameter_role_assignment_id\":\"residual_swiglu_"
           "mlp_parameter_roles_v1\",\"projection_name\":\"optimizer_state_"
           "compatibility_sha256\"}";
  if (value.size() > maximum_byte_count) {
    refuse("byte_count");
  }
  std::vector<std::byte> bytes;
  bytes.reserve(value.size());
  for (const char character : value) {
    bytes.push_back(static_cast<std::byte>(character));
  }
  return bytes;
}

std::string OptimizerStateCompatibility::sha256() const {
  return cryptography::sha256_hex(canonical_bytes());
}

std::optional<std::string_view> OptimizerStateCompatibility::first_difference(
    const OptimizerStateCompatibility &other) const noexcept {
  if (model_sha256_ != other.model_sha256_) {
    return "model_sha256";
  }
  if (optimizer_variant_ != other.optimizer_variant_) {
    return "optimizer_variant";
  }
  if (master_data_type_ != other.master_data_type_) {
    return "master_dtype";
  }
  if (std::bit_cast<std::uint32_t>(beta_one_) !=
      std::bit_cast<std::uint32_t>(other.beta_one_)) {
    return "beta_one";
  }
  if (std::bit_cast<std::uint32_t>(beta_two_) !=
      std::bit_cast<std::uint32_t>(other.beta_two_)) {
    return "beta_two";
  }
  return std::nullopt;
}

OptimizerStateCompatibility
optimizer_state_compatibility(const AdmittedConfiguration &configuration) {
  const auto &optimizer = configuration.optimizer_configuration();
  if (!optimizer.has_value()) {
    refuse("optimizer_variant");
  }
  const auto master =
      configuration.execution_configuration().data_types().master;
  if (master != NumericDataType::fp32) {
    refuse("master_dtype");
  }
  return OptimizerStateCompatibility(
      model_sha256(configuration.model_configuration()),
      optimizer->optimizer_variant(), optimizer->beta_one(), master,
      optimizer->beta_two());
}

OptimizerStateCompatibility
parse_optimizer_state_compatibility(std::span<const std::byte> bytes,
                                    std::string_view expected_sha256) {
  if (bytes.empty() ||
      bytes.size() > OptimizerStateCompatibility::maximum_byte_count ||
      !digest_is_valid(expected_sha256) ||
      cryptography::sha256_hex(bytes) != expected_sha256) {
    refuse("sha256");
  }
  const auto document = detail::parse_canonical_document(bytes);
  const auto *record = std::get_if<detail::JsonObject>(&document.storage);
  if (record == nullptr || !std::ranges::equal(record->names, fields)) {
    refuse("fields");
  }
  require_text(*record, 2U, "cohort_bias_correction_freeze_reset_v1");
  require_text(*record, 3U, "fp32");
  if (!digest_is_valid(text(*record, 4U))) {
    refuse("model_sha256");
  }
  require_text(*record, 5U, "adamw_with_cohort_products_v1");
  require_text(*record, 7U, "optimizer_state_tensorpack_and_ledger_v1");
  const auto &variant_text = text(*record, 8U);
  OptimizerVariant variant = OptimizerVariant::adamw32;
  if (variant_text == "hybrid_blockwise_adamw8bit") {
    variant = OptimizerVariant::hybrid_blockwise_adamw8bit;
  } else if (variant_text != "adamw32") {
    refuse("optimizer_variant");
  }
  require_text(*record, 6U, codec(variant));
  require_text(*record, 9U, "residual_swiglu_mlp_update_cohorts_v1");
  require_text(*record, 10U, "residual_swiglu_mlp_parameter_roles_v1");
  require_text(*record, 11U, "optimizer_state_compatibility_sha256");
  OptimizerStateCompatibility result(text(*record, 4U), variant,
                                     beta(*record, 0U), NumericDataType::fp32,
                                     beta(*record, 1U));
  if (!std::ranges::equal(result.canonical_bytes(), bytes)) {
    refuse("canonical_bytes");
  }
  return result;
}

} // namespace kamerton::configuration
