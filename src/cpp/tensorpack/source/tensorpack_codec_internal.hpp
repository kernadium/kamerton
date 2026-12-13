#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include "kamerton/tensorpack/serialization.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace kamerton::tensorpack::detail {

namespace wire = ::kamerton::tensorpack::serialization;

[[nodiscard]] std::uint8_t
element_data_type_wire_code(dtypes::ElementDataType element_data_type);
[[nodiscard]] dtypes::ElementDataType
element_data_type_from_wire_code(std::uint8_t value);
[[nodiscard]] bool canonical_tensor_name(std::string_view name) noexcept;
void require_budget(std::uint64_t file_bytes, std::uint32_t tensor_count,
                    std::uint64_t payload_bytes, ResourceBudget budget);
void require_sha256(std::span<const std::byte> bytes,
                    std::string_view expected_sha256);

} // namespace kamerton::tensorpack::detail
