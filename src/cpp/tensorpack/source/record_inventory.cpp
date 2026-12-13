#include "kamerton/tensorpack/record_inventory.hpp"

#include <limits>

namespace kamerton::tensorpack {
namespace wire = serialization;

ResourceBudget record_resource_budget(std::span<const TensorRecord> records) {
  if (records.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw TensorPackFormatError(
        "record inventory exceeds TensorPack count width");
  }
  std::uint64_t file_bytes = wire::file_header_size;
  std::uint64_t payload_bytes = 0U;
  for (const auto &record : records) {
    const auto metadata = wire::checked_add(
        wire::record_header_size + wire::alignment - 1U,
        wire::checked_add(record.name().size(),
                          wire::checked_multiply(record.shape().size(), 8U)));
    file_bytes = wire::checked_add(
        file_bytes, wire::checked_add(metadata, record.payload().size()));
    payload_bytes = wire::checked_add(payload_bytes, record.payload().size());
  }
  return {
      .maximum_file_bytes = file_bytes,
      .maximum_tensor_count = static_cast<std::uint32_t>(records.size()),
      .maximum_total_payload_bytes = payload_bytes,
  };
}

std::vector<RecordExtent>
authenticated_record_inventory(std::span<const std::byte> bytes,
                               std::string_view expected_sha256,
                               ResourceBudget budget) {
  const auto pack = read_tensor_pack(bytes, expected_sha256, budget);
  std::vector<RecordExtent> inventory;
  inventory.reserve(pack.records().size());
  std::size_t offset = wire::file_header_size;
  for (const auto &record : pack.records()) {
    // The reader already verified CRCs, canonical names, extents, padding and
    // EOF. Retain the authenticated physical headers, not proposed metadata.
    const auto name_bytes = wire::read_unsigned(bytes, offset, 2U);
    const auto dtype = wire::read_unsigned(bytes, offset, 1U);
    const auto rank = wire::read_unsigned(bytes, offset, 1U);
    offset += wire::record_header_size - 4U;
    const auto dimensions_and_name =
        wire::checked_add(name_bytes, wire::checked_multiply(rank, 8U));
    auto payload_offset = wire::checked_add(offset, dimensions_and_name);
    payload_offset =
        wire::checked_add(payload_offset, wire::padding_for(payload_offset));
    if (payload_offset > std::numeric_limits<std::size_t>::max()) {
      throw TensorPackFormatError("record payload offset exceeds native size");
    }
    inventory.push_back({
        .name = record.name(),
        .dtype_code = static_cast<std::uint8_t>(dtype),
        .shape_dimensions = {record.shape().begin(), record.shape().end()},
        .payload_offset_bytes = payload_offset,
        .payload_byte_count = record.payload().size(),
    });
    offset = static_cast<std::size_t>(
        wire::checked_add(payload_offset, record.payload().size()));
  }
  return inventory;
}

} // namespace kamerton::tensorpack
