#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../current_golden_test_support.hpp"
#include "calibrated_canonical_transport.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::calibrated_test_support {

[[nodiscard]] inline std::vector<std::byte>
copy_pack_bytes(std::span<const std::byte> bytes) {
  return {bytes.begin(), bytes.end()};
}

template <typename Mutate>
[[nodiscard]] inline std::vector<std::byte>
rewrite_pack_records(std::span<const std::byte> pack_bytes,
                     std::string_view target_name, const Mutate &mutate) {
  const auto pack = read_tensorpack_bytes(pack_bytes);
  std::vector<tensorpack::TensorRecord> records;
  records.reserve(pack.records().size());
  for (const auto &record : pack.records()) {
    auto dtype = record.element_data_type();
    std::vector<std::uint64_t> shape(record.shape().begin(),
                                     record.shape().end());
    auto payload = copy_pack_bytes(record.payload());
    if (record.name() != target_name || mutate(dtype, shape, payload)) {
      records.emplace_back(record.name(), dtype, std::move(shape),
                           std::move(payload));
    }
  }
  return write_tensorpack_records(records);
}

[[nodiscard]] inline std::vector<std::byte>
mutate_pack_first_f32(std::span<const std::byte> pack_bytes,
                      std::string_view target_name, float replacement) {
  return rewrite_pack_records(
      pack_bytes, target_name,
      [&](auto &, auto &, std::vector<std::byte> &payload) {
        std::size_t offset = 0U;
        tensorpack::serialization::write_unsigned(
            payload, offset, std::bit_cast<std::uint32_t>(replacement), 4U);
        return true;
      });
}

[[nodiscard]] inline std::vector<std::byte>
mutate_pack_bf16_bits(std::span<const std::byte> pack_bytes,
                      std::string_view target_name, std::uint16_t xor_mask) {
  return rewrite_pack_records(
      pack_bytes, target_name,
      [&](auto &, auto &, std::vector<std::byte> &payload) {
        std::size_t offset = 0U;
        const auto current = static_cast<std::uint16_t>(
            tensorpack::serialization::read_unsigned(payload, offset, 2U));
        offset = 0U;
        tensorpack::serialization::write_unsigned(
            payload, offset, static_cast<std::uint16_t>(current ^ xor_mask),
            2U);
        return true;
      });
}

[[nodiscard]] inline std::vector<std::byte>
transpose_pack_record_shape(std::span<const std::byte> pack_bytes,
                            std::string_view target_name) {
  return rewrite_pack_records(
      pack_bytes, target_name,
      [](auto &, std::vector<std::uint64_t> &shape, auto &) {
        if (shape.size() == 2U) {
          std::swap(shape[0U], shape[1U]);
        }
        return true;
      });
}

[[nodiscard]] inline std::vector<std::byte>
retype_pack_record_f32_to_bf16(std::span<const std::byte> pack_bytes,
                               std::string_view target_name) {
  return rewrite_pack_records(
      pack_bytes, target_name,
      [](dtypes::ElementDataType &dtype, auto &,
         std::vector<std::byte> &payload) {
        dtype = dtypes::ElementDataType::bfloat16;
        std::vector<std::byte> narrowed(payload.size() / 2U);
        for (std::size_t idx = 0U; idx < payload.size() / 4U; ++idx) {
          narrowed[idx * 2U] = payload[(idx * 4U) + 2U];
          narrowed[(idx * 2U) + 1U] = payload[(idx * 4U) + 3U];
        }
        payload = std::move(narrowed);
        return true;
      });
}

[[nodiscard]] inline std::vector<std::byte>
omit_pack_record(std::span<const std::byte> pack_bytes,
                 std::string_view omitted_name) {
  return rewrite_pack_records(pack_bytes, omitted_name,
                              [](auto &, auto &, auto &) { return false; });
}

[[nodiscard]] inline std::vector<std::byte>
perturb_first_f32_ulp(std::span<const std::byte> pack_bytes,
                      std::string_view target_name) {
  const auto pack = read_tensorpack_bytes(pack_bytes);
  const auto *record = pack.find(target_name);
  if (record == nullptr) {
    throw std::runtime_error("missing record for ULP perturbation");
  }
  std::size_t offset = 0U;
  const auto raw = static_cast<std::uint32_t>(
      tensorpack::serialization::read_unsigned(record->payload(), offset, 4U));
  return mutate_pack_first_f32(pack_bytes, target_name,
                               std::bit_cast<float>(raw + 1U));
}

struct DescriptorStatePair final {
  std::span<const std::byte> descriptor_bytes;
  std::span<const std::byte> state_bytes;
};

[[nodiscard]] inline std::vector<std::byte>
rebind_descriptor_state_identity(DescriptorStatePair pair) {
  namespace wire = contracts::protocol::detail;
  auto doc = wire::parse_protocol_json(pair.descriptor_bytes);
  auto &state_tp = test::mutable_field(doc, "state_tensorpack");
  test::mutable_field(state_tp, "byte_count") = {
      .storage = std::to_string(pair.state_bytes.size())};
  test::mutable_field(state_tp, "sha256") = {
      .storage = cryptography::sha256_hex(pair.state_bytes)};
  return wire::canonicalize_protocol_json(doc);
}

[[nodiscard]] inline std::vector<std::byte>
load_case_bytes(const std::filesystem::path &repository,
                const artifacts::ArtifactPayload &manifest,
                std::string_view role) {
  return copy_pack_bytes(
      current_golden_test_support::case_artifact(repository, manifest, role)
          .bytes());
}

} // namespace kamerton::calibrated_test_support
