#include "kamerton/contracts/protocol/common_selftest_input.hpp"

#include <algorithm>
#include <charconv>
#include <memory>
#include <set>
#include <string>
#include <type_traits>

#include "kamerton/cryptography/sha256.hpp"
#include "selftest_input_internal.hpp"

namespace kamerton::contracts::protocol {
namespace {
namespace wire = detail;
constexpr std::string_view role = "retained common selftest input";

[[noreturn]] void invalid() {
  throw ProtocolError(ProtocolErrorCode::invalid_request_schema,
                      "retained common selftest input is invalid");
}

const std::string &text(const wire::JsonObject &object, std::string_view name) {
  return wire::require_string(wire::required(object, name, role), role);
}

template <typename Word> Word hex_word(const wire::JsonValue &value) {
  const auto &bits = wire::require_string(value, role);
  if (bits.size() != sizeof(Word) * 2U ||
      !std::ranges::all_of(bits, [](char digit) {
        return (digit >= '0' && digit <= '9') || (digit >= 'a' && digit <= 'f');
      })) {
    invalid();
  }
  Word result = 0U;
  const auto *end = std::to_address(bits.end());
  const auto parsed = std::from_chars(bits.data(), end, result, 16);
  if (parsed.ec != std::errc{} || parsed.ptr != end) {
    invalid();
  }
  return result;
}

const wire::JsonValue::Array &vectors(const wire::JsonObject &object) {
  const auto &values =
      wire::require_array(wire::required(object, "vectors", role), role);
  if (values.empty()) {
    invalid();
  }
  return values;
}

const wire::JsonObject &unique_case_vector(const wire::JsonValue &value,
                                           std::set<std::string> &identities) {
  const auto &vector = wire::require_object(value, role);
  if (!selftest_input_internal::insert_nonempty_unique_case_id(
          identities, text(vector, "case_id"))) {
    invalid();
  }
  return vector;
}

std::vector<std::uint64_t> scalar_route(const wire::JsonObject &routes,
                                        std::string_view route_id,
                                        std::string_view destination) {
  const auto &route =
      wire::require_object(wire::required(routes, route_id, role), role);
  if (text(route, "route_id") != route_id ||
      text(route, "source_dtype") != "fp64" ||
      text(route, "destination_dtype") != destination ||
      text(route, "rounding") != "round_to_nearest_ties_to_even" ||
      !wire::require_array(wire::required(route, "intermediate_dtypes", role),
                           role)
           .empty()) {
    invalid();
  }
  std::vector<std::uint64_t> result;
  std::set<std::string> identities;
  for (const auto &value : vectors(route)) {
    const auto &vector = unique_case_vector(value, identities);
    result.push_back(
        hex_word<std::uint64_t>(wire::required(vector, "source_bits", role)));
  }
  return result;
}

ScalarConversionInputs scalar_inputs(const wire::JsonObject &object) {
  if (text(object, "schema") != "kamerton.scalar-conversion-kat/v1" ||
      text(object, "asset_id") != "scalar_conversion_direct_rne_v1") {
    invalid();
  }
  const auto &routes =
      wire::require_object(wire::required(object, "routes", role), role);
  constexpr std::array fields{
      std::string_view{"fp64_to_bf16_direct_rne_v1"},
      std::string_view{"fp64_to_fp32_direct_rne_v1"},
  };
  wire::require_exact_fields(routes, fields, role);
  return {
      .bf16_source_words = scalar_route(routes, fields[0U], "bf16"),
      .fp32_source_words = scalar_route(routes, fields[1U], "fp32"),
  };
}

NormalConversionInputs normal_inputs(const wire::JsonObject &object) {
  if (text(object, "output_encoding") !=
          "binary32_little_endian_vector_order" ||
      !wire::is_lower_sha256(text(object, "strict_math_sha256"))) {
    invalid();
  }
  NormalConversionInputs result;
  std::set<std::string> identities;
  for (const auto &value : vectors(object)) {
    const auto &vector = unique_case_vector(value, identities);
    result.word_pairs.push_back({
        hex_word<std::uint32_t>(
            wire::required(vector, "first_word_bits", role)),
        hex_word<std::uint32_t>(
            wire::required(vector, "second_word_bits", role)),
    });
  }
  return result;
}

PermutationInputs permutation_inputs(const wire::JsonObject &object) {
  if (text(object, "output_encoding") != "uint32_little_endian_vector_order") {
    invalid();
  }
  PermutationInputs result;
  for (const auto &value : vectors(object)) {
    const auto &vector = wire::require_object(value, role);
    const auto &counter = wire::require_array(
        wire::required(vector, "counter_words", role), role);
    const auto &key =
        wire::require_array(wire::required(vector, "key_words", role), role);
    if (counter.size() != 4U || key.size() != 2U) {
      invalid();
    }
    std::array<std::uint32_t, 6U> words{};
    for (std::size_t index = 0U; index < 4U; ++index) {
      words[index] = hex_word<std::uint32_t>(counter[index]);
    }
    words[4U] = hex_word<std::uint32_t>(key[0U]);
    words[5U] = hex_word<std::uint32_t>(key[1U]);
    result.counter_key_words.push_back(words);
  }
  return result;
}

struct RetainedInputIdentity final {
  std::string_view field;
  std::string_view name;
  std::string_view contract;
};

ArtifactReference retained_reference(const wire::JsonObject &object,
                                     const RetainedInputIdentity &selected) {
  const auto &reference =
      wire::require_object(wire::required(object, selected.field, role), role);
  const auto &digest = text(reference, "sha256");
  if (text(reference, "role") != selected.name ||
      text(reference, "contract_id") != selected.contract ||
      text(reference, "media_type") != "application/json" ||
      !wire::is_lower_sha256(digest) ||
      !wire::is_canonical_positive_u64(text(reference, "byte_count")) ||
      text(reference, "path") !=
          "objects/sha256/" + digest.substr(0U, 2U) + "/" + digest) {
    invalid();
  }
  return {std::string(selected.name),    text(reference, "contract_id"),
          text(reference, "media_type"), text(reference, "path"),
          text(reference, "byte_count"), digest};
}

} // namespace

CommonSelftestInput
decode_common_selftest_input(std::span<const std::byte> bytes,
                             const ArtifactReference &selected) {
  if (selected.media_type() != "application/json" ||
      selected.byte_count() != std::to_string(bytes.size()) ||
      !wire::is_lower_sha256(selected.sha256()) ||
      cryptography::sha256_hex(bytes) != selected.sha256()) {
    invalid();
  }
  const auto document = wire::parse_protocol_json(bytes);
  if (!std::ranges::equal(wire::canonicalize_protocol_json(document), bytes)) {
    invalid();
  }
  const auto &object = wire::require_object(document, role);
  if (text(object, "contract_id") != selected.contract_id()) {
    invalid();
  }
  if (selected.contract_id() == "kamerton:scalar_conversion_kat:1.0") {
    return scalar_inputs(object);
  }
  const auto &fixture = text(object, "fixture_id");
  if (selected.contract_id() == engine_protocol_contract_id) {
    if (fixture == "normal_random_numbers_kat") {
      return normal_inputs(object);
    }
    if (fixture == "random_permutation_kat") {
      return permutation_inputs(object);
    }
  }
  if (selected.contract_id() == engine_protocol_contract_id &&
      fixture == "initialization_kat") {
    return InitializationInputs{
        .configuration =
            retained_reference(object,
                               {
                                   .field = "configuration",
                                   .name = "configuration",
                                   .contract = "kamerton:configuration:1.0",
                               }),
        .initialization_input =
            retained_reference(object,
                               {
                                   .field = "initialization_input",
                                   .name = "selftest_initialization_input",
                                   .contract = "kamerton:initialization:1.0",
                               }),
    };
  }
  invalid();
}

ContentIdentity
common_selftest_output_identity(const CommonSelftestInput &input,
                                std::span<const std::byte> payload) {
  const auto name = std::visit(
      [](const auto &operation) -> std::string {
        using Operation = std::decay_t<decltype(operation)>;
        if constexpr (std::is_same_v<Operation, ScalarConversionInputs>) {
          return "scalar_conversion";
        } else if constexpr (std::is_same_v<Operation,
                                            NormalConversionInputs>) {
          return "normal_random_numbers";
        } else if constexpr (std::is_same_v<Operation, PermutationInputs>) {
          return "random_permutation";
        } else {
          return "initial_parameters";
        }
      },
      input);
  const bool tensor = std::holds_alternative<InitializationInputs>(input);
  return content_identity(
      ArtifactReference{name,
                        tensor ? "kamerton:tensorpack:1.0"
                               : std::string(engine_protocol_contract_id),
                        tensor ? "application/vnd.kamerton.tensorpack.v1"
                               : "application/octet-stream",
                        "private_observation", std::to_string(payload.size()),
                        cryptography::sha256_hex(payload)});
}

std::vector<std::byte> little_endian_words(std::span<const std::uint32_t> words,
                                           std::uint8_t word_bytes) {
  if (word_bytes != 2U && word_bytes != 4U) {
    invalid();
  }
  std::vector<std::byte> result;
  for (const auto word : words) {
    if (word_bytes == 2U && word > 0xffffU) {
      invalid();
    }
    for (std::uint8_t lane = 0U; lane < word_bytes; ++lane) {
      result.push_back(static_cast<std::byte>((word >> (8U * lane)) & 0xffU));
    }
  }
  return result;
}

std::optional<configuration::AdmittedConfiguration>
bind_selftest_configuration(std::span<const std::byte> source,
                            const detail::JsonValue &execution) {
  auto document = detail::parse_protocol_json(source);
  auto &record = std::get<detail::JsonObject>(document.storage);
  const auto position = std::ranges::find(
      record.names, std::string_view("execution_configuration"));
  if (position == record.names.end()) {
    return std::nullopt;
  }
  static_cast<void>(detail::parse_requested_execution(execution));
  auto owned_execution = detail::parse_protocol_json(
      detail::canonicalize_protocol_json(execution));
  record.values[static_cast<std::size_t>(position - record.names.begin())] =
      std::move(owned_execution);
  const auto bytes = detail::canonicalize_protocol_json(document);
  return ::kamerton::configuration::validate_configuration(
      ::kamerton::configuration::parse_configuration(
          bytes, bytes.size(), cryptography::sha256_hex(bytes)));
}

} // namespace kamerton::contracts::protocol
