#include "../optimizer_internal.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace kamerton::hip::optimizer::detail {
namespace {

// contract: OPT-STATE-001 block_layout.block_size; each q8 tensor keeps one
// first-moment and one second-moment scale per 256 consecutive elements (the
// last block may be shorter), so changing it changes every persisted q8 scale
// count. It is not a GPU workgroup size.
constexpr std::size_t block_size = 256U;
constexpr std::uint32_t sign_bit = std::uint32_t{1} << 31U;
constexpr std::uint32_t magnitude_mask = sign_bit - 1U;

void validate_logical(OptimizerMomentKind kind, std::span<const float> values) {
  for (const float value : values) {
    require_finite(value, "logical optimizer moment");
    if (kind == OptimizerMomentKind::second && value < 0.0F) {
      throw OptimizerError(OptimizerErrorCode::invalid_state,
                           "second_moment contains a negative value");
    }
  }
}

[[nodiscard]] std::uint8_t zero_code(OptimizerMomentKind kind) {
  return kind == OptimizerMomentKind::first ? std::uint8_t{127U}
                                            : std::uint8_t{0U};
}

} // namespace

[[nodiscard]] std::uint8_t
nearest_code(float value, const std::array<float, 256U> &codebook) {
  const double exact_value = static_cast<double>(value);
  std::uint32_t low = 0U;
  std::uint32_t high = static_cast<std::uint32_t>(codebook.size());
  while (low < high) {
    const std::uint32_t middle = (low + high) / 2U;
    if (static_cast<double>(codebook[middle]) < exact_value) {
      low = middle + 1U;
    } else {
      high = middle;
    }
  }
  if (low == 0U) {
    return 0U;
  }
  if (low == codebook.size()) {
    return static_cast<std::uint8_t>(codebook.size() - 1U);
  }
  const double lower_distance =
      exact_value - static_cast<double>(codebook[low - 1U]);
  const double upper_distance =
      static_cast<double>(codebook[low]) - exact_value;
  return static_cast<std::uint8_t>(
      upper_distance < lower_distance ? low : (low - 1U));
}

namespace {

[[nodiscard]] float encode_block(OptimizerMomentKind kind,
                                 std::span<const float> logical,
                                 std::span<std::uint8_t> codes) {
  std::uint32_t maximum_magnitude = 0U;
  for (const float value : logical) {
    maximum_magnitude =
        std::max(maximum_magnitude,
                 std::bit_cast<std::uint32_t>(value) & magnitude_mask);
  }
  if (maximum_magnitude == 0U) {
    std::ranges::fill(codes, zero_code(kind));
    return 0.0F;
  }
  const float scale = std::bit_cast<float>(maximum_magnitude);
  const auto &codebook = q8_codebook(kind);
  for (std::size_t offset = 0U; offset < logical.size(); ++offset) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(logical[offset]);
    if (kind == OptimizerMomentKind::first && (bits & magnitude_mask) == 0U) {
      codes[offset] = zero_code(kind);
    } else {
      codes[offset] =
          nearest_code(divide_binary32(logical[offset], scale), codebook);
    }
  }
  return scale;
}

void validate_encoded_block(OptimizerMomentKind kind, float scale,
                            std::span<const std::uint8_t> codes) {
  require_finite(scale, "q8 moment scale");
  if (scale < 0.0F || (scale == 0.0F && std::signbit(scale))) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "q8 moment scale is not canonical nonnegative fp32");
  }
  if ((std::bit_cast<std::uint32_t>(scale) & magnitude_mask) == 0U) {
    if (!std::ranges::all_of(codes, [kind](std::uint8_t code) {
          return code == zero_code(kind);
        })) {
      throw OptimizerError(OptimizerErrorCode::invalid_state,
                           "zero-scale q8 block has a noncanonical code");
    }
    return;
  }
  // Necessary encoder endpoints only: signed code0 is not -1, and decoded
  // absmax need not equal the original producer scale. Never re-encode here.
  const bool has_endpoint =
      kind == OptimizerMomentKind::first
          ? std::ranges::any_of(
                codes,
                [](std::uint8_t code) { return code == 0U || code == 255U; })
          : std::ranges::find(codes, std::uint8_t{255U}) != codes.end();
  if (!has_endpoint) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "nonzero q8 block lacks its scale endpoint code");
  }
}

struct EncodeBlockTarget final {
  std::span<std::uint8_t> codes;
  std::span<float> scales;
};

void encode_blocks(OptimizerMomentKind kind, std::span<const float> logical,
                   EncodeBlockTarget target,
                   std::span<const std::uint8_t> changed) {
  const std::size_t element_count = logical.size();
  for (std::size_t block = 0U; block < target.scales.size(); ++block) {
    const std::size_t start = block * block_size;
    const std::size_t length = std::min(block_size, element_count - start);
    if (!changed.empty() &&
        std::ranges::none_of(changed.subspan(start, length),
                             [](std::uint8_t value) { return value != 0U; })) {
      continue;
    }
    target.scales[block] = encode_block(kind, logical.subspan(start, length),
                                        target.codes.subspan(start, length));
  }
}

[[nodiscard]] Q8MomentStorage
encode_changed_blocks(OptimizerMomentKind kind, const Q8MomentStorage &previous,
                      std::span<const float> logical,
                      const configuration::TensorShape &shape,
                      std::span<const std::uint8_t> changed) {
  const std::size_t element_count =
      native_extent(shape.checked_element_count());
  const std::size_t scale_count =
      native_extent(q8_block_count(shape.checked_element_count()));
  if (logical.size() != element_count || changed.size() != element_count ||
      previous.shape() != shape ||
      previous.moment_code().size() != element_count ||
      previous.moment_scale().size() != scale_count) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "changed q8 moment layout is inconsistent");
  }
  authenticate_q8_codebooks();
  validate_logical(kind, logical);
  std::vector<std::uint8_t> codes(previous.moment_code().begin(),
                                  previous.moment_code().end());
  std::vector<float> scales(previous.moment_scale().begin(),
                            previous.moment_scale().end());
  encode_blocks(kind, logical, {.codes = codes, .scales = scales}, changed);
  return OptimizerStateAccess::q8(std::move(codes), std::move(scales), shape);
}

} // namespace

Q8MomentStorage encode_q8(OptimizerMomentKind kind,
                          std::span<const float> logical_moment,
                          const configuration::TensorShape &shape) {
  if (logical_moment.empty() ||
      logical_moment.size() != native_extent(shape.checked_element_count())) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "q8 logical moment extent differs from its shape");
  }
  authenticate_q8_codebooks();
  validate_logical(kind, logical_moment);
  std::vector<std::uint8_t> codes(logical_moment.size());
  const std::size_t scale_count =
      native_extent(q8_block_count(shape.checked_element_count()));
  std::vector<float> scales(scale_count);
  encode_blocks(kind, logical_moment, {.codes = codes, .scales = scales}, {});
  return OptimizerStateAccess::q8(std::move(codes), std::move(scales), shape);
}

std::vector<float> decode_q8(OptimizerMomentKind kind,
                             const Q8MomentStorage &storage) {
  const std::size_t element_count =
      native_extent(storage.shape().checked_element_count());
  const std::size_t scale_count =
      native_extent(q8_block_count(storage.shape().checked_element_count()));
  if (storage.moment_code().size() != element_count ||
      storage.moment_scale().size() != scale_count) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "q8 moment record extent differs from its shape");
  }
  authenticate_q8_codebooks();
  const auto &codebook = q8_codebook(kind);
  std::vector<float> logical(element_count);
  for (std::size_t block = 0U; block < scale_count; ++block) {
    const std::size_t start = block * block_size;
    const std::size_t length = std::min(block_size, element_count - start);
    const float scale = storage.moment_scale()[block];
    const auto codes = storage.moment_code().subspan(start, length);
    validate_encoded_block(kind, scale, codes);
    for (std::size_t offset = 0U; offset < length; ++offset) {
      logical[start + offset] =
          multiply_binary32(scale, codebook[codes[offset]]);
    }
  }
  validate_logical(kind, logical);
  return logical;
}

OptimizerMomentStorage
store_moment(OptimizerMomentKind kind, const OptimizerMomentStorage &previous,
             std::span<const float> logical_moment,
             const configuration::TensorShape &shape,
             std::span<const std::uint8_t> changed_elements) {
  if (std::holds_alternative<Q8MomentStorage>(previous)) {
    return encode_changed_blocks(kind, std::get<Q8MomentStorage>(previous),
                                 logical_moment, shape, changed_elements);
  }
  if (changed_elements.size() != logical_moment.size()) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "changed fp32 moment layout is inconsistent");
  }
  return dtypes::OwnedTensor<float>(
      std::vector<float>(logical_moment.begin(), logical_moment.end()), shape);
}

} // namespace kamerton::hip::optimizer::detail
