#include "kamerton/tensorpack/tensorpack.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

#include "kamerton/tensorpack/serialization.hpp"
#include "tensorpack_codec_internal.hpp"

namespace kamerton::tensorpack::detail {

[[nodiscard]] std::uint8_t
element_data_type_wire_code(dtypes::ElementDataType element_data_type) {
  switch (element_data_type) {
  case dtypes::ElementDataType::binary32:
    return 1U;
  case dtypes::ElementDataType::binary64:
    return 2U;
  case dtypes::ElementDataType::binary16:
    return 3U;
  case dtypes::ElementDataType::bfloat16:
    return 4U;
  case dtypes::ElementDataType::unsigned8:
    return 5U;
  case dtypes::ElementDataType::signed8:
    return 6U;
  case dtypes::ElementDataType::unsigned32:
    return 7U;
  case dtypes::ElementDataType::unsigned64:
    return 8U;
  }
  throw TensorPackFormatError(
      "TensorPack element data type is outside the closed wire registry");
}

[[nodiscard]] dtypes::ElementDataType
element_data_type_from_wire_code(std::uint8_t value) {
  switch (value) {
  case 1U:
    return dtypes::ElementDataType::binary32;
  case 2U:
    return dtypes::ElementDataType::binary64;
  case 3U:
    return dtypes::ElementDataType::binary16;
  case 4U:
    return dtypes::ElementDataType::bfloat16;
  case 5U:
    return dtypes::ElementDataType::unsigned8;
  case 6U:
    return dtypes::ElementDataType::signed8;
  case 7U:
    return dtypes::ElementDataType::unsigned32;
  case 8U:
    return dtypes::ElementDataType::unsigned64;
  default:
    throw TensorPackFormatError("unknown TensorPack data type code");
  }
}

void require_budget(std::uint64_t file_bytes, std::uint32_t tensor_count,
                    std::uint64_t payload_bytes, ResourceBudget budget) {
  if (file_bytes > budget.maximum_file_bytes ||
      tensor_count > budget.maximum_tensor_count ||
      payload_bytes > budget.maximum_total_payload_bytes) {
    throw TensorPackFormatError(
        "TensorPack exceeds the caller resource budget");
  }
}

void require_sha256(std::span<const std::byte> bytes,
                    std::string_view expected_sha256) {
  if (!wire::is_lowercase_sha256(expected_sha256)) {
    throw TensorPackFormatError(
        "expected SHA-256 must have 64 lowercase hexadecimal digits");
  }
  const std::string actual = hash_tensor_pack(bytes);
  if (!wire::sha256_equal(actual, expected_sha256)) {
    throw TensorPackFormatError("TensorPack SHA-256 mismatch");
  }
}

} // namespace kamerton::tensorpack::detail

namespace kamerton::tensorpack {
namespace {

using detail::element_data_type_wire_code;
using detail::require_budget;
namespace wire = ::kamerton::tensorpack::serialization;

struct RecordLayout final {
  const TensorRecord *record;
  std::uint64_t padding;
};

struct WritePlan final {
  std::uint64_t file_bytes;
  std::uint32_t tensor_count;
  std::vector<RecordLayout> layouts;
};

struct RecordExtent final {
  std::uint64_t file_bytes;
  std::uint64_t padding;
};

struct WriteExtent final {
  std::uint64_t file_bytes;
  std::uint32_t tensor_count;
};

void require_distinct_names(std::span<const TensorRecord> records) {
  for (std::size_t left_index = 0U; left_index < records.size(); ++left_index) {
    for (std::size_t right_index = left_index + 1U;
         right_index < records.size(); ++right_index) {
      if (records[left_index].name() == records[right_index].name()) {
        throw TensorPackFormatError("duplicate TensorPack tensor name");
      }
    }
  }
}

[[nodiscard]] const TensorRecord *
next_canonical_record(std::span<const TensorRecord> records,
                      const TensorRecord *previous) noexcept {
  const TensorRecord *next = nullptr;
  for (const TensorRecord &candidate : records) {
    if (previous != nullptr &&
        !wire::unsigned_utf8_less(previous->name(), candidate.name())) {
      continue;
    }
    if (next == nullptr ||
        wire::unsigned_utf8_less(candidate.name(), next->name())) {
      next = &candidate;
    }
  }
  return next;
}

[[nodiscard]] RecordExtent record_extent(std::uint64_t file_bytes,
                                         const TensorRecord &record) {
  file_bytes = wire::checked_add(file_bytes, wire::record_header_size);
  const std::uint64_t shape_bytes = wire::checked_multiply(
      static_cast<std::uint64_t>(record.shape().size()), 8U);
  file_bytes = wire::checked_add(file_bytes, shape_bytes);
  file_bytes = wire::checked_add(
      file_bytes, static_cast<std::uint64_t>(record.name().size()));
  const std::uint64_t padding = wire::padding_for(file_bytes);
  file_bytes = wire::checked_add(file_bytes, padding);
  file_bytes = wire::checked_add(
      file_bytes, static_cast<std::uint64_t>(record.payload().size()));
  return RecordExtent{.file_bytes = file_bytes, .padding = padding};
}

[[nodiscard]] WriteExtent preflight_write(std::span<const TensorRecord> records,
                                          ResourceBudget budget) {
  if (records.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw TensorPackFormatError("TensorPack tensor count exceeds unsigned-32");
  }
  require_distinct_names(records);

  std::uint64_t file_bytes = wire::file_header_size;
  std::uint64_t total_payload_bytes = 0U;
  const TensorRecord *previous = nullptr;
  for (std::size_t canonical_index = 0U; canonical_index < records.size();
       ++canonical_index) {
    const TensorRecord *record = next_canonical_record(records, previous);
    if (record == nullptr) {
      throw TensorPackFormatError(
          "internal TensorPack canonical-order failure");
    }
    file_bytes = record_extent(file_bytes, *record).file_bytes;
    total_payload_bytes =
        wire::checked_add(total_payload_bytes,
                          static_cast<std::uint64_t>(record->payload().size()));
    previous = record;
  }

  const std::uint32_t tensor_count = static_cast<std::uint32_t>(records.size());
  require_budget(file_bytes, tensor_count, total_payload_bytes, budget);
  if (file_bytes > std::numeric_limits<std::size_t>::max()) {
    throw TensorPackFormatError(
        "TensorPack cannot fit in this implementation's address space");
  }
  return WriteExtent{.file_bytes = file_bytes, .tensor_count = tensor_count};
}

[[nodiscard]] std::vector<const TensorRecord *>
canonical_records(std::span<const TensorRecord> records) {
  std::vector<const TensorRecord *> sorted;
  sorted.reserve(records.size());
  for (const TensorRecord &record : records) {
    sorted.push_back(&record);
  }
  std::ranges::sort(
      sorted, [](const TensorRecord *left, const TensorRecord *right) {
        return wire::unsigned_utf8_less(left->name(), right->name());
      });
  for (std::size_t index = 1U; index < sorted.size(); ++index) {
    if (sorted[index - 1U]->name() == sorted[index]->name()) {
      throw TensorPackFormatError("duplicate TensorPack tensor name");
    }
  }
  return sorted;
}

[[nodiscard]] WritePlan plan_write(std::span<const TensorRecord> records,
                                   ResourceBudget budget) {
  // The exact canonical-order size and caller budget are proven before either
  // writer-owned vector allocates from untrusted record counts or byte sizes.
  const WriteExtent extent = preflight_write(records, budget);
  const std::vector<const TensorRecord *> sorted = canonical_records(records);
  std::uint64_t file_bytes = wire::file_header_size;
  std::vector<RecordLayout> layouts;
  layouts.reserve(sorted.size());
  for (const TensorRecord *record : sorted) {
    const RecordExtent record_layout = record_extent(file_bytes, *record);
    file_bytes = record_layout.file_bytes;
    layouts.push_back(
        RecordLayout{.record = record, .padding = record_layout.padding});
  }
  if (file_bytes != extent.file_bytes) {
    throw TensorPackFormatError("internal TensorPack preflight mismatch");
  }
  return WritePlan{
      .file_bytes = extent.file_bytes,
      .tensor_count = extent.tensor_count,
      .layouts = std::move(layouts),
  };
}

void write_file_header(std::span<std::byte> output, std::size_t &offset,
                       std::uint32_t tensor_count) {
  std::ranges::copy(wire::magic, output.begin());
  offset = wire::magic.size();
  wire::write_unsigned(output, offset, 1U, 2U);
  wire::write_unsigned(output, offset, 0U, 2U);
  wire::write_unsigned(output, offset, tensor_count, 4U);
  wire::write_unsigned(output, offset, wire::alignment, 4U);
  wire::write_unsigned(output, offset, 0U, 4U);
}

void write_record(std::span<std::byte> output, std::size_t &offset,
                  const RecordLayout &layout) {
  const TensorRecord &record = *layout.record;
  wire::write_unsigned(output, offset, record.name().size(), 2U);
  wire::write_unsigned(output, offset,
                       element_data_type_wire_code(record.element_data_type()),
                       1U);
  wire::write_unsigned(output, offset, record.shape().size(), 1U);
  wire::write_unsigned(output, offset, 0U, 4U);
  wire::write_unsigned(output, offset, record.element_count(), 8U);
  wire::write_unsigned(output, offset, record.payload().size(), 8U);
  wire::write_unsigned(output, offset, wire::crc32_iso_hdlc(record.payload()),
                       4U);
  wire::write_unsigned(output, offset, 0U, 4U);
  for (const std::uint64_t dimension : record.shape()) {
    wire::write_unsigned(output, offset, dimension, 8U);
  }
  for (const char value : record.name()) {
    output[offset++] =
        static_cast<std::byte>(static_cast<unsigned char>(value));
  }
  offset += static_cast<std::size_t>(layout.padding);
  std::copy(record.payload().begin(), record.payload().end(),
            std::span{output}.subspan(offset).begin());
  offset += record.payload().size();
}

} // namespace

std::vector<std::byte> write_tensor_pack(std::span<const TensorRecord> records,
                                         ResourceBudget budget) {
  const WritePlan plan = plan_write(records, budget);
  std::vector<std::byte> output(static_cast<std::size_t>(plan.file_bytes),
                                std::byte{0});
  std::size_t offset = 0U;
  write_file_header(output, offset, plan.tensor_count);
  for (const RecordLayout &layout : plan.layouts) {
    write_record(output, offset, layout);
  }
  if (offset != output.size()) {
    throw TensorPackFormatError("internal TensorPack length mismatch");
  }

  static_cast<void>(read_tensor_pack(output, hash_tensor_pack(output), budget));
  return output;
}

} // namespace kamerton::tensorpack
