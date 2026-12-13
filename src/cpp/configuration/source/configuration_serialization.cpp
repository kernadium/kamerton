#include "configuration_internal.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include "kamerton/configuration/initialization.hpp"

namespace kamerton::configuration::detail {
namespace {

struct DecimalParts final {
  bool negative;
  std::string digits;
  int decimal_position;
};

struct ExponentParts final {
  std::string_view coefficient;
  int exponent;
};

struct CoefficientParts final {
  std::string digits;
  int decimal_position;
};

[[nodiscard]] int parse_exponent(std::string_view text) {
  int value = 0;
  const char *const text_end = text.end();
  const auto [end, error] = std::from_chars(text.begin(), text_end, value);
  if (error != std::errc{} || end != text_end) {
    throw ConfigurationError("binary64 formatter produced an invalid exponent");
  }
  return value;
}

[[nodiscard]] int parse_signed_exponent(std::string_view text) {
  const bool negative = text.starts_with('-');
  if (negative || text.starts_with('+')) {
    text.remove_prefix(1U);
  }
  const int exponent = parse_exponent(text);
  return negative ? -exponent : exponent;
}

[[nodiscard]] ExponentParts split_exponent(std::string_view shortest) {
  const std::size_t exponent_offset = shortest.find_first_of("eE");
  if (exponent_offset == std::string_view::npos) {
    return ExponentParts{.coefficient = shortest, .exponent = 0};
  }
  return ExponentParts{
      .coefficient = shortest.substr(0U, exponent_offset),
      .exponent = parse_signed_exponent(shortest.substr(exponent_offset + 1U)),
  };
}

[[nodiscard]] CoefficientParts coefficient_parts(std::string_view coefficient,
                                                 int exponent) {
  const std::size_t point_offset = coefficient.find('.');
  int decimal_position = point_offset == std::string_view::npos
                             ? static_cast<int>(coefficient.size())
                             : static_cast<int>(point_offset);
  decimal_position += exponent;

  std::string digits;
  digits.reserve(coefficient.size());
  for (const char character : coefficient) {
    if (character != '.') {
      digits.push_back(character);
    }
  }
  while (digits.size() > 1U && digits.front() == '0') {
    digits.erase(digits.begin());
    --decimal_position;
  }
  while (digits.size() > 1U && digits.back() == '0') {
    digits.pop_back();
  }
  return CoefficientParts{
      .digits = std::move(digits),
      .decimal_position = decimal_position,
  };
}

[[nodiscard]] DecimalParts decimal_parts(std::string_view shortest) {
  const bool negative = shortest.starts_with('-');
  if (negative) {
    shortest.remove_prefix(1U);
  }
  const ExponentParts exponent = split_exponent(shortest);
  CoefficientParts coefficient =
      coefficient_parts(exponent.coefficient, exponent.exponent);
  return DecimalParts{
      .negative = negative,
      .digits = std::move(coefficient.digits),
      .decimal_position = coefficient.decimal_position,
  };
}

[[nodiscard]] std::string fixed_notation(const DecimalParts &parts) {
  std::string result = parts.negative ? "-" : "";
  if (parts.decimal_position <= 0) {
    result += "0.";
    result.append(static_cast<std::size_t>(-parts.decimal_position), '0');
    result += parts.digits;
  } else if (std::cmp_greater_equal(parts.decimal_position,
                                    parts.digits.size())) {
    result += parts.digits;
    result.append(static_cast<std::size_t>(parts.decimal_position) -
                      parts.digits.size(),
                  '0');
  } else {
    const auto position = static_cast<std::size_t>(parts.decimal_position);
    result.append(parts.digits, 0U, position);
    result.push_back('.');
    result += std::string_view(parts.digits).substr(position);
  }
  return result;
}

[[nodiscard]] std::string exponential_notation(const DecimalParts &parts) {
  const int exponent = parts.decimal_position - 1;
  std::string result = parts.negative ? "-" : "";
  result.push_back(parts.digits.front());
  if (parts.digits.size() > 1U) {
    result.push_back('.');
    result.append(parts.digits, 1U, std::string::npos);
  }
  result.push_back('e');
  if (exponent >= 0) {
    result.push_back('+');
  }
  result += std::to_string(exponent);
  return result;
}

void append_quoted(std::string &target, std::string_view value) {
  target.push_back('"');
  target.append(value);
  target.push_back('"');
}

void append_string_field(std::string_view field, std::string &target,
                         std::string_view value) {
  append_quoted(target, field);
  target.push_back(':');
  append_quoted(target, value);
}

void append_integer_field(std::string &target, std::string_view field,
                          std::int32_t value) {
  append_quoted(target, field);
  target.push_back(':');
  target += std::to_string(value);
}

void append_number_field(std::string &target, std::string_view field,
                         double value) {
  append_quoted(target, field);
  target.push_back(':');
  target += format_canonical_number(value);
}

void append_execution(std::string &target,
                      const ExecutionConfiguration &value) {
  const auto &identity = value.target();
  const auto &dtypes = value.data_types();
  const auto fields =
      std::to_array<std::pair<std::string_view, std::string_view>>({
          {"accumulation_dtype", identifier(dtypes.accumulation)},
          {"backend_id", identity.backend_id},
          {"compute_dtype", identifier(dtypes.compute)},
          {"configuration_id", identity.configuration_id},
          {"device_id", identity.device_id},
          {"engine_id", identity.engine_id},
          {"master_dtype", identifier(dtypes.master)},
          {"materialization_permission", value.materialization_permission()},
          {"provider_id", identity.provider_id},
          {"storage_dtype", identifier(dtypes.storage)},
          {"target_id", identity.target_id},
      });
  target += "\"execution_configuration\":{";
  for (std::size_t index = 0U; index < fields.size(); ++index) {
    if (index > 0U) {
      target.push_back(',');
    }
    append_string_field(fields[index].first, target, fields[index].second);
  }
  target.push_back('}');
}

void append_model(std::string &target, const ModelConfiguration &value) {
  target += "\"model_configuration\":{";
  append_integer_field(target, "block_count", value.block_count());
  target.push_back(',');
  append_integer_field(target, "input_width", value.input_width());
  target.push_back(',');
  append_integer_field(target, "intermediate_width",
                       value.intermediate_width());
  target.push_back(',');
  append_integer_field(target, "model_width", value.model_width());
  target += value.output_bias() ? ",\"output_bias\":true,"
                                : ",\"output_bias\":false,";
  append_integer_field(target, "output_width", value.output_width());
  target.push_back(',');
  append_number_field(target, "rms_epsilon", value.rms_epsilon());
  target.push_back('}');
}

void append_optimizer(std::string &target,
                      const std::optional<OptimizerConfiguration> &value) {
  target += "\"optimizer_configuration\":";
  if (!value.has_value()) {
    target += "null";
    return;
  }
  target.push_back('{');
  append_number_field(target, "beta_one",
                      static_cast<double>(value->beta_one()));
  target.push_back(',');
  append_number_field(target, "beta_two",
                      static_cast<double>(value->beta_two()));
  target.push_back(',');
  append_number_field(target, "learning_rate",
                      static_cast<double>(value->learning_rate()));
  target.push_back(',');
  append_number_field(target, "optimizer_epsilon",
                      static_cast<double>(value->optimizer_epsilon()));
  target.push_back(',');
  append_string_field("optimizer_variant", target,
                      identifier(value->optimizer_variant()));
  target += ",\"variant_payload\":{},";
  append_number_field(target, "weight_decay",
                      static_cast<double>(value->weight_decay()));
  target.push_back('}');
}

void append_workload(std::string &target,
                     const std::optional<WorkloadConfiguration> &value) {
  target += "\"workload_configuration\":";
  if (!value.has_value()) {
    target += "null";
    return;
  }
  target.push_back('{');
  append_integer_field(target, "batch_size", value->batch_size());
  target += ",\"loss_identity\":";
  const auto loss = value->loss_identity();
  if (loss.has_value()) {
    append_quoted(target, identifier(*loss));
  } else {
    target += "null";
  }
  target.push_back('}');
}

[[nodiscard]] std::vector<std::byte> text_bytes(std::string_view text) {
  return ascii_bytes(text);
}

} // namespace

std::string format_canonical_number(double value) {
  if (!std::isfinite(value)) {
    throw ConfigurationError("canonical JSON numbers must be finite");
  }
  if (value == 0.0) {
    return "0";
  }

  std::array<char, 32> buffer{};
  const auto [end, error] = std::to_chars(buffer.begin(), buffer.end(), value,
                                          std::chars_format::general);
  if (error != std::errc{}) {
    throw ConfigurationError("binary64 value could not be formatted");
  }
  const DecimalParts parts = decimal_parts(std::string_view(buffer).substr(
      0U, static_cast<std::size_t>(end - buffer.begin())));
  const int exponent = parts.decimal_position - 1;
  return exponent >= -6 && exponent < 21 ? fixed_notation(parts)
                                         : exponential_notation(parts);
}

void append_escaped_json_string(std::string &target, std::string_view value) {
  constexpr std::string_view escaped_characters = "\"\\\b\f\n\r\t";
  constexpr std::string_view escape_codes = "\"\\bfnrt";
  constexpr std::string_view hexadecimal = "0123456789abcdef";
  target.push_back('"');
  for (const char raw : value) {
    const std::size_t short_escape = escaped_characters.find(raw);
    const auto character = static_cast<unsigned char>(raw);
    if (short_escape != std::string_view::npos) {
      target.push_back('\\');
      target.push_back(escape_codes[short_escape]);
    } else if (character < 0x20U) {
      target += "\\u00";
      target.push_back(hexadecimal[character >> 4U]);
      target.push_back(hexadecimal[character & 0x0fU]);
    } else {
      target.push_back(raw);
    }
  }
  target.push_back('"');
}

std::string escaped_json_string(std::string_view value) {
  std::string output;
  append_escaped_json_string(output, value);
  return output;
}

std::vector<std::byte>
serialize_configuration(const ConfigurationRecord &record) {
  std::string text = "{\"contract_id\":\"";
  text += AdmittedConfiguration::contract_id;
  text += "\",";
  append_execution(text, record.execution_configuration());
  text.push_back(',');
  append_model(text, record.model_configuration());
  text.push_back(',');
  append_optimizer(text, record.optimizer_configuration());
  text.push_back(',');
  append_workload(text, record.workload_configuration());
  text.push_back('}');
  return text_bytes(text);
}

std::vector<std::byte> serialize_initialization_input(std::uint64_t seed) {
  return text_bytes("{\"parameter_seed\":\"" + format_parameter_seed(seed) +
                    "\"}");
}

std::vector<std::byte>
serialize_model_projection(const ModelConfiguration &model) {
  std::string text = "{";
  append_integer_field(text, "block_count", model.block_count());
  text.push_back(',');
  append_integer_field(text, "input_width", model.input_width());
  text.push_back(',');
  append_integer_field(text, "intermediate_width", model.intermediate_width());
  text += ",\"model_graph_semantics_id\":\"residual_swiglu_mlp_v1\",";
  append_integer_field(text, "model_width", model.model_width());
  text += model.output_bias() ? ",\"output_bias\":true,"
                              : ",\"output_bias\":false,";
  append_integer_field(text, "output_width", model.output_width());
  text += ",\"projection_name\":\"model_sha256\",";
  append_number_field(text, "rms_epsilon", model.rms_epsilon());
  text.push_back('}');
  return text_bytes(text);
}

} // namespace kamerton::configuration::detail
