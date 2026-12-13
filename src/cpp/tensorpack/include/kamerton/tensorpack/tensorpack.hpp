#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "kamerton/dtypes/element_data_type.hpp"
#include "kamerton/dtypes/tensor.hpp"
#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::tensorpack {

using serialization::TensorPackFormatError;

/** Caller-owned implementation resource ceiling; it is not serialized. */
struct ResourceBudget final {
  std::uint64_t maximum_file_bytes;
  std::uint32_t maximum_tensor_count;
  std::uint64_t maximum_total_payload_bytes;
};

/** Immutable validated tensor record. */
class TensorRecord final {
public:
  TensorRecord(std::string name, dtypes::ElementDataType data_type,
               std::vector<std::uint64_t> shape,
               std::vector<std::byte> payload);

  [[nodiscard]] const std::string &name() const noexcept { return name_; }
  [[nodiscard]] dtypes::ElementDataType element_data_type() const noexcept {
    return data_type_;
  }
  [[nodiscard]] std::span<const std::uint64_t> shape() const noexcept {
    return shape_;
  }
  [[nodiscard]] std::uint64_t element_count() const noexcept {
    return element_count_;
  }
  [[nodiscard]] std::span<const std::byte> payload() const noexcept {
    return payload_;
  }

  friend bool operator==(const TensorRecord &, const TensorRecord &) = default;

private:
  std::string name_;
  dtypes::ElementDataType data_type_;
  std::vector<std::uint64_t> shape_;
  std::uint64_t element_count_;
  std::vector<std::byte> payload_;
};

/** Copies FP32/BF16 storage into the canonical little-endian record.
 * Finiteness belongs to numerical admission; every storage bit is preserved. */
template <typename Element>
[[nodiscard]] TensorRecord
tensor_record(std::string name, const dtypes::OwnedTensor<Element> &tensor) {
  static_assert(std::is_same_v<Element, float> ||
                std::is_same_v<Element, dtypes::BFloat16>);
  constexpr bool bfloat = std::is_same_v<Element, dtypes::BFloat16>;
  constexpr std::size_t width = bfloat ? 2U : 4U;
  const auto byte_count =
      serialization::checked_multiply(tensor.values().size(), width);
  if (byte_count > std::vector<std::byte>{}.max_size()) {
    throw TensorPackFormatError("native tensor payload exceeds address space");
  }
  std::vector<std::byte> payload(static_cast<std::size_t>(byte_count));
  std::size_t offset = 0U;
  for (const auto value : tensor.values()) {
    if constexpr (bfloat) {
      serialization::write_unsigned(payload, offset, value.bits(), width);
    } else {
      serialization::write_unsigned(payload, offset,
                                    std::bit_cast<std::uint32_t>(value), width);
    }
  }
  return TensorRecord(
      std::move(name),
      bfloat ? dtypes::ElementDataType::bfloat16
             : dtypes::ElementDataType::binary32,
      std::vector<std::uint64_t>(tensor.shape().dimensions().begin(),
                                 tensor.shape().dimensions().end()),
      std::move(payload));
}

/** Authenticated, canonical-order TensorPack value. */
class TensorPack final {
public:
  explicit TensorPack(std::vector<TensorRecord> records);

  [[nodiscard]] std::span<const TensorRecord> records() const noexcept {
    return records_;
  }
  [[nodiscard]] const TensorRecord *find(std::string_view name) const noexcept;

  friend bool operator==(const TensorPack &, const TensorPack &) = default;

private:
  std::vector<TensorRecord> records_;
};

/** Encodes one canonical TensorPack and validates it by a complete reread. */
[[nodiscard]] std::vector<std::byte>
write_tensor_pack(std::span<const TensorRecord> records, ResourceBudget budget);

/** Returns the canonical lowercase SHA-256 identity of exact file bytes. */
[[nodiscard]] std::string hash_tensor_pack(std::span<const std::byte> bytes);

/** Authenticates and decodes one complete TensorPack. */
[[nodiscard]] TensorPack read_tensor_pack(std::span<const std::byte> bytes,
                                          std::string_view expected_sha256,
                                          ResourceBudget budget);

/** Returns a named record only after complete-file authentication and
 * validation. */
[[nodiscard]] TensorRecord read_tensor_pack(std::span<const std::byte> bytes,
                                            std::string_view expected_sha256,
                                            std::string_view name,
                                            ResourceBudget budget);

template <typename ErrorFactory>
[[nodiscard]] std::vector<std::byte>
encode_checked_binary32_payload(std::span<const float> values,
                                const ErrorFactory &overflow_error) {
  if (values.size() > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw overflow_error();
  }
  return serialization::encode_little_endian_binary32(values);
}

template <typename ErrorFactory>
[[nodiscard]] TensorRecord make_binary32_tensor_record(
    std::string_view canonical_name, std::span<const std::uint64_t> dimensions,
    std::span<const float> values, const ErrorFactory &overflow_error) {
  return TensorRecord(
      std::string(canonical_name), dtypes::ElementDataType::binary32,
      std::vector<std::uint64_t>(dimensions.begin(), dimensions.end()),
      encode_checked_binary32_payload(values, overflow_error));
}

template <typename ErrorFactory>
[[nodiscard]] std::vector<float>
decode_checked_binary32_values(const TensorRecord &record,
                               const ErrorFactory &partial_error) {
  const std::span<const std::byte> payload = record.payload();
  if ((payload.size() % sizeof(float)) != 0U) {
    throw partial_error();
  }
  return serialization::binary32_values(payload);
}

template <typename ErrorFactory>
[[nodiscard]] const TensorRecord &
require_tensor_record(const TensorRecord *record,
                      dtypes::ElementDataType data_type,
                      std::span<const std::uint64_t> expected_dimensions,
                      const ErrorFactory &mismatch_error) {
  if (record == nullptr || record->element_data_type() != data_type ||
      !std::ranges::equal(record->shape(), expected_dimensions)) {
    throw mismatch_error();
  }
  return *record;
}

template <typename ErrorFactory>
[[nodiscard]] const TensorRecord &require_binary32_tensor_record(
    const TensorPack &pack, std::string_view canonical_name,
    std::span<const std::uint64_t> expected_dimensions,
    const ErrorFactory &mismatch_error) {
  return require_tensor_record(pack.find(canonical_name),
                               dtypes::ElementDataType::binary32,
                               expected_dimensions, mismatch_error);
}

template <typename ErrorType, auto MismatchCode, typename Plan,
          typename Consumer>
void for_each_plan_binary32_record(const Plan &plan, const TensorPack &pack,
                                   const Consumer &consume) {
  if (pack.records().size() != plan.size()) {
    throw ErrorType(
        MismatchCode,
        "engine-state TensorPack count disagrees with its parameter plan");
  }
  for (const auto descriptor : plan) {
    const TensorRecord &record = require_binary32_tensor_record(
        pack, descriptor.name().canonical_name(),
        descriptor.shape().dimensions(), [] {
          return ErrorType(MismatchCode,
                           "engine-state TensorPack record disagrees "
                           "with its parameter plan");
        });
    consume(descriptor, record);
  }
}

template <typename ErrorType, auto RefusedCode>
[[nodiscard]] TensorPack
read_tensor_pack_or_throw(std::span<const std::byte> bytes,
                          std::string_view expected_sha256,
                          ResourceBudget budget) {
  try {
    return read_tensor_pack(bytes, expected_sha256, budget);
  } catch (const TensorPackFormatError &error) {
    throw ErrorType(RefusedCode, error.what());
  }
}

template <typename ErrorType, auto RefusedCode>
[[nodiscard]] std::vector<std::byte>
write_tensor_pack_or_throw(std::span<const TensorRecord> records,
                           ResourceBudget budget) {
  try {
    return write_tensor_pack(records, budget);
  } catch (const TensorPackFormatError &error) {
    throw ErrorType(RefusedCode, error.what());
  }
}

struct ResourceBudgetTotals final {
  std::uint64_t file_bytes = serialization::file_header_size;
  std::uint64_t payload_bytes = 0U;
};

struct TensorRecordBudgetSpec final {
  std::uint64_t rank;
  std::uint64_t name_bytes;
  std::uint64_t element_count;
  std::uint64_t element_bytes;
  std::uint64_t copies;
};

template <typename AddFn, typename MultiplyFn>
void accumulate_tensor_record_budget(ResourceBudgetTotals &totals,
                                     const TensorRecordBudgetSpec &spec,
                                     const AddFn &checked_add,
                                     const MultiplyFn &checked_multiply) {
  const std::uint64_t payload =
      checked_multiply(spec.element_count, spec.element_bytes);
  totals.payload_bytes =
      checked_add(totals.payload_bytes, checked_multiply(payload, spec.copies));
  std::uint64_t record = checked_add(
      serialization::record_header_size,
      checked_multiply(spec.rank, std::uint64_t{sizeof(std::uint64_t)}));
  record = checked_add(record, spec.name_bytes);
  record = checked_add(record, serialization::alignment - 1U);
  record = checked_add(record, payload);
  totals.file_bytes =
      checked_add(totals.file_bytes, checked_multiply(record, spec.copies));
}

template <typename AddFn, typename MultiplyFn>
[[nodiscard]] ResourceBudget uniform_tensor_pack_budget(
    std::uint32_t count, const TensorRecordBudgetSpec &spec,
    const AddFn &checked_add, const MultiplyFn &checked_multiply) {
  ResourceBudgetTotals totals{};
  accumulate_tensor_record_budget(totals, spec, checked_add, checked_multiply);
  return ResourceBudget{
      .maximum_file_bytes = totals.file_bytes,
      .maximum_tensor_count = count,
      .maximum_total_payload_bytes = totals.payload_bytes,
  };
}

template <typename Shape, typename AddFn, typename MultiplyFn>
[[nodiscard]] ResourceBudget
single_tensor_pack_budget(std::string_view name, const Shape &shape,
                          std::uint64_t element_bytes, const AddFn &checked_add,
                          const MultiplyFn &checked_multiply) {
  return uniform_tensor_pack_budget(
      1U,
      {
          .rank = shape.rank(),
          .name_bytes = name.size(),
          .element_count = shape.checked_element_count(),
          .element_bytes = element_bytes,
          .copies = 1U,
      },
      checked_add, checked_multiply);
}

template <typename ErrorType, auto OverflowCode, typename Plan,
          typename VisitPrototypes, typename AddFn, typename MultiplyFn>
[[nodiscard]] ResourceBudget parameter_plan_resource_budget(
    const Plan &plan, const VisitPrototypes &visit_prototypes,
    const AddFn &checked_add, const MultiplyFn &checked_multiply) {
  if (plan.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw ErrorType(OverflowCode,
                    "engine-state tensor count exceeds unsigned 32-bit");
  }
  ResourceBudgetTotals totals{};
  visit_prototypes(plan, [&](const auto &descriptor, std::uint64_t copies) {
    accumulate_tensor_record_budget(
        totals,
        {
            .rank = descriptor.shape().rank(),
            .name_bytes = descriptor.name().canonical_name().size(),
            .element_count = descriptor.shape().checked_element_count(),
            .element_bytes = sizeof(float),
            .copies = copies,
        },
        checked_add, checked_multiply);
  });
  return ResourceBudget{
      .maximum_file_bytes = totals.file_bytes,
      .maximum_tensor_count = static_cast<std::uint32_t>(plan.size()),
      .maximum_total_payload_bytes = totals.payload_bytes,
  };
}

template <typename ErrorType, auto OverflowCode, typename Bounds,
          typename AddFn, typename MultiplyFn>
[[nodiscard]] ResourceBudget activation_cache_resource_budget(
    const Bounds &bounds, std::string_view overflow_message,
    const AddFn &checked_add, const MultiplyFn &checked_multiply) {
  if (bounds.record_count > std::numeric_limits<std::uint32_t>::max()) {
    throw ErrorType(OverflowCode, overflow_message);
  }
  return uniform_tensor_pack_budget(
      static_cast<std::uint32_t>(bounds.record_count),
      {
          .rank = 2U,
          .name_bytes = bounds.maximum_name_bytes,
          .element_count = bounds.maximum_elements,
          .element_bytes = sizeof(float),
          .copies = bounds.record_count,
      },
      checked_add, checked_multiply);
}

} // namespace kamerton::tensorpack
