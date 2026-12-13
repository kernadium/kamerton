#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "../../../test/current_configuration_test_support.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/kokkos/optimizer/step.hpp"

namespace kamerton::kokkos::optimizer::test_support {

[[nodiscard]] inline ::kamerton::configuration::AdmittedConfiguration
admit_optimizer_variant(std::string_view text,
                        ::kamerton::configuration::OptimizerVariant variant) {
  namespace config = ::kamerton::configuration;
  std::string payload(text);
  if (variant != config::OptimizerVariant::adamw32) {
    config::test_support::replace_once(
        payload, "\"optimizer_variant\":\"adamw32\"",
        "\"optimizer_variant\":\"" + std::string(config::identifier(variant)) +
            "\"");
  }
  return config::test_support::admit(payload);
}

[[nodiscard]] inline ::kamerton::configuration::AdmittedConfiguration
training_configuration(
    const ::kamerton::configuration::ModelConfiguration &model,
    ::kamerton::configuration::NumericDataType dtype,
    std::int32_t batch_size = 1,
    ::kamerton::configuration::OptimizerVariant variant =
        ::kamerton::configuration::OptimizerVariant::adamw32) {
  namespace config = ::kamerton::configuration;
  namespace wire = ::kamerton::contracts::protocol::detail;
  auto document = wire::parse_protocol_json(
      config::serialize_configuration(config::test_support::graph_configuration(
          model, batch_size, config::LossIdentity::mean_squared_error, dtype)));
  std::string optimizer_text(config::test_support::training_text);
  if (variant != config::OptimizerVariant::adamw32) {
    config::test_support::replace_once(
        optimizer_text, "\"optimizer_variant\":\"adamw32\"",
        "\"optimizer_variant\":\"" + std::string(config::identifier(variant)) +
            "\"");
  }
  auto optimizer_document =
      wire::parse_protocol_json(config::test_support::bytes(optimizer_text));
  auto &object = std::get<wire::JsonObject>(document.storage);
  auto &optimizer_object =
      std::get<wire::JsonObject>(optimizer_document.storage);
  const auto optimizer_index = static_cast<std::size_t>(
      std::ranges::find(object.names, "optimizer_configuration") -
      object.names.begin());
  const auto source_index = static_cast<std::size_t>(
      std::ranges::find(optimizer_object.names, "optimizer_configuration") -
      optimizer_object.names.begin());
  // The graph-only fixture deliberately has no optimizer. Install the existing
  // training fixture's real optimizer, then authenticate the complete document.
  object.values[optimizer_index] =
      std::move(optimizer_object.values[source_index]);
  const auto bytes = wire::canonicalize_protocol_json(document);
  return config::validate_configuration(config::parse_configuration(
      bytes, bytes.size(), cryptography::sha256_hex(bytes)));
}

/** Synthetic semantic input for private device-unit tests, never ordinary
 * artifact authority. Ordinary tests derive the original artifact projection.
 */
inline OptimizerTransactionIdentity
synthetic_transaction(std::string_view label = "private_optimizer_fixture") {
  return OptimizerTransactionIdentity(::kamerton::cryptography::sha256_hex(
      std::as_bytes(std::span(label.data(), label.size()))));
}

} // namespace kamerton::kokkos::optimizer::test_support
