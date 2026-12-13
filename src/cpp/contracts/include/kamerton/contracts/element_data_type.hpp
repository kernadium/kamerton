#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace kamerton::contracts {

/** Closed numerical element-data-type identity roster. */
enum class ElementDataType : std::uint8_t {
  binary32,
  binary64,
  binary16,
  bfloat16,
  unsigned8,
  signed8,
  unsigned32,
  unsigned64,
};

[[nodiscard]] std::string_view identifier(ElementDataType data_type);
[[nodiscard]] std::size_t byte_count(ElementDataType data_type);
[[nodiscard]] ElementDataType
element_data_type_from_identifier(std::string_view value);

} // namespace kamerton::contracts
