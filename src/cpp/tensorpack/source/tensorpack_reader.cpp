#include "kamerton/tensorpack/tensorpack.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/tensorpack/serialization.hpp"
#include "tensorpack_codec_internal.hpp"

namespace kamerton::tensorpack {
namespace {

using detail::element_data_type_from_wire_code;
using detail::require_budget;
using detail::require_sha256;
namespace wire = ::kamerton::tensorpack::serialization;

struct RecordHeader final {
  std::uint64_t name_size;
  std::uint8_t data_type_code;
  std::uint64_t rank;
  std::uint64_t element_count;
  std::uint64_t payload_size;
  std::uint32_t payload_crc;
};

struct DecodedShape final {
  dtypes::ElementDataType element_data_type;
  std::vector<std::uint64_t> dimensions;
};

class TensorPackReader final {
public:
  TensorPackReader(std::span<const std::byte> bytes,
                   std::string_view expected_sha256, ResourceBudget budget,
                   std::optional<std::string_view> requested_name)
      : bytes_(bytes), expected_sha256_(expected_sha256), budget_(budget),
        requested_name_(requested_name) {}

  [[nodiscard]] TensorPack read_all() {
    std::vector<TensorRecord> records = read_records();
    return TensorPack(std::move(records));
  }

  [[nodiscard]] TensorRecord read_named() {
    const std::vector<TensorRecord> records = read_records();
    if (records.empty()) {
      throw TensorPackFormatError(
          "TensorPack does not contain the requested tensor");
    }
    return records.front();
  }

private:
  [[nodiscard]] std::vector<TensorRecord> read_records() {
    require_budget(static_cast<std::uint64_t>(bytes_.size()), 0U, 0U, budget_);
    require_sha256(bytes_, expected_sha256_);
    const std::uint32_t declared_count = read_file_header();
    std::vector<TensorRecord> records;
    records.reserve(requested_name_.has_value() ? 1U : declared_count);
    for (std::uint32_t record_index = 0U; record_index < declared_count;
         ++record_index) {
      std::optional<TensorRecord> record = read_record(declared_count);
      if (record.has_value()) {
        records.push_back(std::move(*record));
      }
    }
    if (offset_ != bytes_.size()) {
      throw TensorPackFormatError("trailing TensorPack bytes");
    }
    return records;
  }

  [[nodiscard]] std::uint32_t read_file_header() {
    if (bytes_.size() < wire::file_header_size) {
      throw TensorPackFormatError("truncated TensorPack file header");
    }
    if (!std::equal(wire::magic.begin(), wire::magic.end(), bytes_.begin())) {
      throw TensorPackFormatError("wrong TensorPack magic");
    }
    offset_ = wire::magic.size();
    const std::uint64_t major = wire::read_unsigned(bytes_, offset_, 2U);
    const std::uint64_t minor = wire::read_unsigned(bytes_, offset_, 2U);
    if (major != 1U || minor != 0U) {
      throw TensorPackFormatError("unsupported TensorPack version");
    }
    const std::uint64_t declared_count =
        wire::read_unsigned(bytes_, offset_, 4U);
    if (declared_count > budget_.maximum_tensor_count) {
      throw TensorPackFormatError(
          "TensorPack exceeds the caller resource budget");
    }
    if (wire::read_unsigned(bytes_, offset_, 4U) != wire::alignment) {
      throw TensorPackFormatError("unsupported TensorPack payload alignment");
    }
    if (wire::read_unsigned(bytes_, offset_, 4U) != 0U) {
      throw TensorPackFormatError("unknown TensorPack file flags");
    }
    if (declared_count >
        (bytes_.size() - wire::file_header_size) / wire::record_header_size) {
      throw TensorPackFormatError(
          "declared TensorPack count cannot fit in the file");
    }
    return static_cast<std::uint32_t>(declared_count);
  }

  [[nodiscard]] RecordHeader read_record_header() {
    const std::uint64_t name_size = wire::read_unsigned(bytes_, offset_, 2U);
    const std::uint8_t data_type_code =
        static_cast<std::uint8_t>(wire::read_unsigned(bytes_, offset_, 1U));
    const std::uint64_t rank = wire::read_unsigned(bytes_, offset_, 1U);
    if (name_size == 0U || name_size > 512U || rank > 8U) {
      throw TensorPackFormatError("invalid TensorPack name size or rank");
    }
    if (wire::read_unsigned(bytes_, offset_, 4U) != 0U) {
      throw TensorPackFormatError("unknown TensorPack record flags");
    }
    const std::uint64_t element_count =
        wire::read_unsigned(bytes_, offset_, 8U);
    const std::uint64_t payload_size = wire::read_unsigned(bytes_, offset_, 8U);
    const std::uint32_t payload_crc =
        static_cast<std::uint32_t>(wire::read_unsigned(bytes_, offset_, 4U));
    if (wire::read_unsigned(bytes_, offset_, 4U) != 0U) {
      throw TensorPackFormatError("nonzero TensorPack reserved field");
    }
    return RecordHeader{
        .name_size = name_size,
        .data_type_code = data_type_code,
        .rank = rank,
        .element_count = element_count,
        .payload_size = payload_size,
        .payload_crc = payload_crc,
    };
  }

  [[nodiscard]] DecodedShape read_shape(const RecordHeader &header) {
    std::vector<std::uint64_t> dimensions;
    dimensions.reserve(static_cast<std::size_t>(header.rank));
    std::uint64_t element_count = 1U;
    for (std::uint64_t dimension_index = 0U; dimension_index < header.rank;
         ++dimension_index) {
      const std::uint64_t dimension = wire::read_unsigned(bytes_, offset_, 8U);
      if (dimension == 0U ||
          element_count >
              std::numeric_limits<std::uint64_t>::max() / dimension) {
        throw TensorPackFormatError("invalid or overflowing TensorPack shape");
      }
      element_count *= dimension;
      dimensions.push_back(dimension);
    }
    if (element_count != header.element_count) {
      throw TensorPackFormatError("TensorPack element count mismatch");
    }
    const dtypes::ElementDataType element_data_type =
        element_data_type_from_wire_code(header.data_type_code);
    const std::uint64_t width = dtypes::byte_count(element_data_type);
    if (element_count > std::numeric_limits<std::uint64_t>::max() / width ||
        element_count * width != header.payload_size) {
      throw TensorPackFormatError("TensorPack payload byte count mismatch");
    }
    return DecodedShape{
        .element_data_type = element_data_type,
        .dimensions = std::move(dimensions),
    };
  }

  // TensorPack admission separately checks payload bytes and declared element
  // count. Owner: CPP shared.
  // NOLINTBEGIN(bugprone-easily-swappable-parameters)
  void admit_payload_size(std::uint64_t payload_size,
                          std::uint32_t declared_count) {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    total_payload_bytes_ =
        wire::checked_add(total_payload_bytes_, payload_size);
    require_budget(static_cast<std::uint64_t>(bytes_.size()), declared_count,
                   total_payload_bytes_, budget_);
  }

  [[nodiscard]] std::string read_name(std::uint64_t name_size) {
    if (offset_ > bytes_.size() || name_size > bytes_.size() - offset_) {
      throw TensorPackFormatError("truncated TensorPack tensor name");
    }
    std::string name;
    name.reserve(static_cast<std::size_t>(name_size));
    for (std::uint64_t name_index = 0U; name_index < name_size; ++name_index) {
      name.push_back(
          static_cast<char>(std::to_integer<unsigned char>(bytes_[offset_++])));
    }
    if (!detail::canonical_tensor_name(name)) {
      throw TensorPackFormatError("tensor name is not canonical");
    }
    if (!previous_name_.empty() &&
        !wire::unsigned_utf8_less(previous_name_, name)) {
      throw TensorPackFormatError(
          "unsorted or duplicate TensorPack tensor names");
    }
    previous_name_ = name;
    return name;
  }

  [[nodiscard]] std::vector<std::byte> read_payload(const RecordHeader &header,
                                                    bool retain) {
    const std::uint64_t padding = wire::padding_for(offset_);
    if (offset_ > bytes_.size() || padding > bytes_.size() - offset_) {
      throw TensorPackFormatError("truncated TensorPack alignment padding");
    }
    for (std::uint64_t padding_index = 0U; padding_index < padding;
         ++padding_index) {
      if (bytes_[offset_++] != std::byte{0}) {
        throw TensorPackFormatError("nonzero TensorPack alignment padding");
      }
    }
    if (offset_ % wire::alignment != 0U || offset_ > bytes_.size() ||
        header.payload_size > bytes_.size() - offset_) {
      throw TensorPackFormatError("misaligned or truncated TensorPack payload");
    }
    const auto payload =
        bytes_.subspan(offset_, static_cast<std::size_t>(header.payload_size));
    if (wire::crc32_iso_hdlc(payload) != header.payload_crc) {
      throw TensorPackFormatError("TensorPack payload CRC mismatch");
    }
    offset_ += static_cast<std::size_t>(header.payload_size);
    if (!retain) {
      return {};
    }
    return std::vector<std::byte>(payload.begin(), payload.end());
  }

  [[nodiscard]] std::optional<TensorRecord>
  read_record(std::uint32_t declared_count) {
    const RecordHeader header = read_record_header();
    DecodedShape shape = read_shape(header);
    admit_payload_size(header.payload_size, declared_count);
    std::string name = read_name(header.name_size);
    const bool retain =
        !requested_name_.has_value() || name == *requested_name_;
    std::vector<std::byte> payload = read_payload(header, retain);
    if (!retain) {
      return std::nullopt;
    }
    return TensorRecord(std::move(name), shape.element_data_type,
                        std::move(shape.dimensions), std::move(payload));
  }

  std::span<const std::byte> bytes_;
  std::string_view expected_sha256_;
  ResourceBudget budget_;
  std::optional<std::string_view> requested_name_;
  std::size_t offset_ = 0U;
  std::string previous_name_;
  std::uint64_t total_payload_bytes_ = 0U;
};

} // namespace

TensorPack read_tensor_pack(std::span<const std::byte> bytes,
                            std::string_view expected_sha256,
                            ResourceBudget budget) {
  return TensorPackReader(bytes, expected_sha256, budget, std::nullopt)
      .read_all();
}

TensorRecord read_tensor_pack(std::span<const std::byte> bytes,
                              std::string_view expected_sha256,
                              std::string_view name, ResourceBudget budget) {
  if (!detail::canonical_tensor_name(name)) {
    throw TensorPackFormatError("requested tensor name is not canonical");
  }
  return TensorPackReader(bytes, expected_sha256, budget, name).read_named();
}

} // namespace kamerton::tensorpack
