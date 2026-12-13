#include "../optimizer_internal.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "q8_codebook_data.hpp"

namespace kamerton::hip::optimizer::detail {
namespace {

constexpr std::size_t entry_count = 256U;
constexpr std::size_t payload_byte_count = entry_count * sizeof(float);
constexpr std::string_view signed_sha256 =
    "e732639a65f497b4ad684bb166a4467708255edd5207757de8b8f0c7e1fda89c";
constexpr std::string_view unsigned_sha256 =
    "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821";

using Payload = std::array<std::byte, payload_byte_count>;

[[nodiscard]] Payload
payload_from_words(const std::array<std::uint32_t, entry_count> &words) {
  Payload payload{};
  ::kamerton::tensorpack::serialization::write_little_endian_u32_words(words,
                                                                       payload);
  return payload;
}

[[nodiscard]] std::array<float, entry_count>
load_table(const std::array<std::uint32_t, entry_count> &words,
           std::string_view expected_sha256) {
  const Payload payload = payload_from_words(words);
  if (cryptography::sha256_hex(payload) != expected_sha256) {
    throw OptimizerError(OptimizerErrorCode::q8_codebook_authentication_failed,
                         "q8 codebook payload digest differs from the active "
                         "OPT-STATE-001 table");
  }
  std::array<float, entry_count> values{};
  for (std::size_t index = 0U; index < values.size(); ++index) {
    values[index] = std::bit_cast<float>(words[index]);
  }
  return values;
}

struct Codebooks final {
  std::array<float, entry_count> signed_first;
  std::array<float, entry_count> unsigned_second;
};

[[nodiscard]] const Codebooks &codebooks() {
  static const Codebooks authenticated{
      .signed_first = load_table(signed_codebook_words, signed_sha256),
      .unsigned_second = load_table(unsigned_codebook_words, unsigned_sha256),
  };
  return authenticated;
}

} // namespace

void authenticate_q8_codebooks() { static_cast<void>(codebooks()); }

const std::array<float, 256U> &q8_codebook(OptimizerMomentKind kind) {
  return kind == OptimizerMomentKind::first ? codebooks().signed_first
                                            : codebooks().unsigned_second;
}

} // namespace kamerton::hip::optimizer::detail
