#include "kamerton/tensorpack/tensorpack.hpp"

#include <cstddef>
#include <span>
#include <string>

#include "kamerton/tensorpack/serialization.hpp"

namespace kamerton::tensorpack {

std::string hash_tensor_pack(std::span<const std::byte> bytes) {
  return ::kamerton::tensorpack::serialization::sha256_hex(bytes);
}

} // namespace kamerton::tensorpack
