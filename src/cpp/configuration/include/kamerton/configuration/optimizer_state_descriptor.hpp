#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "kamerton/configuration/optimizer_state_compatibility.hpp"

namespace kamerton::configuration {

/** Exact nonempty byte-member identity; no backend or resident state. */
class PayloadIdentity final {
public:
  PayloadIdentity(std::uint64_t byte_count, std::string sha256);
  [[nodiscard]] std::uint64_t byte_count() const noexcept {
    return byte_count_;
  }
  [[nodiscard]] const std::string &sha256() const & noexcept { return sha256_; }
  [[nodiscard]] const std::string &sha256() const && = delete;
  friend bool operator==(const PayloadIdentity &,
                         const PayloadIdentity &) = default;

private:
  std::uint64_t byte_count_;
  std::string sha256_;
};

inline constexpr std::size_t maximum_optimizer_descriptor_byte_count = 1404U;

/** Closed wire envelope; members remain independently owned by each engine. */
struct OptimizerStateDescriptor final {
  std::string configuration_sha256;
  OptimizerStateCompatibility compatibility;
  OptimizerVariant optimizer_variant;
  std::string parameter_generation_id;
  PayloadIdentity neuron_reset_generation_ledger;
  PayloadIdentity state_tensorpack;
};

[[nodiscard]] PayloadIdentity
payload_identity(std::span<const std::byte> bytes);
[[nodiscard]] std::vector<std::byte>
encode_optimizer_state_descriptor(const OptimizerStateDescriptor &descriptor);
[[nodiscard]] OptimizerStateDescriptor
decode_optimizer_state_descriptor(std::span<const std::byte> bytes,
                                  const PayloadIdentity &identity);

} // namespace kamerton::configuration
