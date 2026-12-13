#include "kamerton/contracts/element_data_type.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace kamerton::contracts {

std::string_view identifier(ElementDataType data_type) {
  static_assert(std::to_underlying(ElementDataType::unsigned64) == 7U);
  static constexpr auto names = std::to_array<std::string_view>(
      {"fp32", "fp64", "fp16", "bf16", "uint8", "int8", "uint32", "uint64"});
  const auto index = std::to_underlying(data_type);
  if (index >= names.size()) {
    throw std::invalid_argument(
        "element data type is outside the closed registry");
  }
  return names.at(index);
}

std::size_t byte_count(ElementDataType data_type) {
  switch (data_type) {
  case ElementDataType::binary32:
  case ElementDataType::unsigned32:
    return 4U;
  case ElementDataType::binary64:
  case ElementDataType::unsigned64:
    return 8U;
  case ElementDataType::binary16:
  case ElementDataType::bfloat16:
    return 2U;
  case ElementDataType::unsigned8:
  case ElementDataType::signed8:
    return 1U;
  }
  throw std::invalid_argument(
      "element data type is outside the closed registry");
}

ElementDataType element_data_type_from_identifier(std::string_view value) {
  for (const ElementDataType candidate : {
           ElementDataType::binary32,
           ElementDataType::binary64,
           ElementDataType::binary16,
           ElementDataType::bfloat16,
           ElementDataType::unsigned8,
           ElementDataType::signed8,
           ElementDataType::unsigned32,
           ElementDataType::unsigned64,
       }) {
    if (identifier(candidate) == value) {
      return candidate;
    }
  }
  throw std::invalid_argument("unknown element data type: " +
                              std::string(value));
}

} // namespace kamerton::contracts
