#pragma once

#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::tensorpack {

/** Physical extents decoded only after complete-file authentication. */
struct RecordExtent final {
  std::string name;
  std::uint8_t dtype_code;
  std::vector<std::uint64_t> shape_dimensions;
  std::uint64_t payload_offset_bytes;
  std::uint64_t payload_byte_count;
};

[[nodiscard]] std::vector<RecordExtent>
authenticated_record_inventory(std::span<const std::byte> bytes,
                               std::string_view expected_sha256,
                               ResourceBudget budget);

/** Derive finite serialization ceilings from an already validated inventory. */
[[nodiscard]] ResourceBudget
record_resource_budget(std::span<const TensorRecord> records);

} // namespace kamerton::tensorpack
