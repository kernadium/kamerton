
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../optimizer_internal.hpp"
#include "kamerton/dtypes/finite_validation.hpp"
#include "kamerton/kokkos/tensorpack/tensorpack.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "persistence_internal.hpp"

namespace kamerton::kokkos::optimizer::inline checkpoint_internal {
namespace {
void require_valid_binary32_word(std::uint32_t bits, Binary32StateRole role) {
  dtypes::validate_finite(bits, dtypes::Binary32Bits{});
  const float value = std::bit_cast<float>(bits);
  if (role == Binary32StateRole::second_moment && value < 0.0F) {
    throw OptimizerError(
        OptimizerErrorCode::invalid_state,
        "optimizer-state second moment contains a negative value");
  }
  if (role == Binary32StateRole::cohort_product &&
      (value < 0.0F || value > 1.0F || bits == 0x8000'0000U)) {
    throw OptimizerError(
        OptimizerErrorCode::invalid_state,
        "optimizer-state cohort product is outside canonical [0,1]");
  }
  if (role == Binary32StateRole::q8_scale &&
      (value < 0.0F || bits == 0x8000'0000U)) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "q8 moment scale is not canonical nonnegative fp32");
  }
}
bool q8_endpoint(OptimizerMomentKind kind, std::uint8_t code) {
  return code == 255U || (kind == OptimizerMomentKind::first && code == 0U);
}
void require_valid_q8_block(std::span<const std::byte> codes,
                            OptimizerMomentKind kind,
                            std::uint32_t scale_bits) {
  const bool zero = (scale_bits & 0x7fff'ffffU) == 0U;
  bool has_endpoint = false;
  for (const std::byte code_byte : codes) {
    const std::uint8_t code = std::to_integer<std::uint8_t>(code_byte);
    const std::uint8_t canonical_zero = kind == OptimizerMomentKind::first
                                            ? std::uint8_t{127U}
                                            : std::uint8_t{0U};
    if (zero && code != canonical_zero) {
      throw OptimizerError(OptimizerErrorCode::invalid_state,
                           "zero-scale q8 block has a noncanonical code");
    }
    has_endpoint = has_endpoint || q8_endpoint(kind, code);
  }
  if (!zero && !has_endpoint) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "nonzero q8 block lacks its scale endpoint");
  }
}
} // namespace
[[nodiscard]] const configuration::OptimizerConfiguration &
require_optimizer(const configuration::AdmittedConfiguration &configuration) {
  if (!configuration.optimizer_configuration().has_value()) {
    throw OptimizerError(
        OptimizerErrorCode::artifact_mismatch,
        "optimizer persistence requires training configuration");
  }
  const configuration::OptimizerConfiguration &optimizer =
      *configuration.optimizer_configuration();
  detail::require_supported_variant(optimizer);
  return optimizer;
}

[[nodiscard]] std::uint64_t
binary32_byte_count(const ::kamerton::configuration::TensorShape &shape) {
  const std::uint64_t elements = shape.checked_element_count();
  if (elements > std::numeric_limits<std::uint64_t>::max() / sizeof(float)) {
    throw OptimizerError(OptimizerErrorCode::extent_unrepresentable,
                         "optimizer-state payload byte count overflowed");
  }
  return elements * sizeof(float);
}

[[nodiscard]] std::uint64_t
unsigned8_byte_count(const ::kamerton::configuration::TensorShape &shape) {
  return shape.checked_element_count();
}

[[nodiscard]] std::vector<std::uint64_t>
dimensions(const ::kamerton::configuration::TensorShape &shape) {
  return std::vector<std::uint64_t>(shape.dimensions().begin(),
                                    shape.dimensions().end());
}
void require_valid_binary32(std::span<const std::byte> payload,
                            Binary32StateRole role) {
  if ((payload.size() % sizeof(float)) != 0U) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "optimizer-state binary32 payload is partial");
  }
  try {
    for (std::size_t offset = 0U; offset < payload.size();) {
      const auto bits = static_cast<std::uint32_t>(
          ::kamerton::tensorpack::serialization::read_unsigned(payload, offset,
                                                               4U));
      require_valid_binary32_word(bits, role);
    }
  } catch (const dtypes::NonFiniteError &error) {
    throw OptimizerError(OptimizerErrorCode::nonfinite_value, error.what());
  }
}
[[nodiscard]] std::string moment_name(std::string_view parameter_name,
                                      OptimizerMomentKind moment) {
  std::string result(parameter_name);
  result.push_back('.');
  result.append(moment == OptimizerMomentKind::first ? "first_moment"
                                                     : "second_moment");
  return result;
}

[[nodiscard]] std::string q8_moment_name(std::string_view parameter_name,
                                         OptimizerMomentKind moment,
                                         Q8MomentComponent component) {
  std::string result = moment_name(parameter_name, moment);
  result.push_back('.');
  result.append(component == Q8MomentComponent::code ? "moment_code"
                                                     : "moment_scale");
  return result;
}
void require_valid_q8(std::span<const std::byte> codes,
                      std::span<const std::byte> scales,
                      OptimizerMomentKind kind, std::uint64_t element_count) {
  constexpr std::uint64_t block_size = 256U;
  const std::uint64_t block_count = detail::q8_block_count(element_count);
  if (codes.size() != element_count ||
      scales.size() != block_count * sizeof(float)) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "q8 moment payload extent changed");
  }
  require_valid_binary32(scales, Binary32StateRole::q8_scale);
  for (std::uint64_t block = 0U; block < block_count; ++block) {
    const std::uint32_t scale_bits =
        ::kamerton::tensorpack::serialization::read_little_endian_u32_at(
            scales, static_cast<std::size_t>(block));
    const std::uint64_t start = block * block_size;
    const std::uint64_t length = std::min(block_size, element_count - start);
    require_valid_q8_block(codes.subspan(static_cast<std::size_t>(start),
                                         static_cast<std::size_t>(length)),
                           kind, scale_bits);
  }
}
void require_record(const shared_tensorpack::TensorRecord *record,
                    dtypes::ElementDataType data_type,
                    std::span<const std::uint64_t> shape) {
  static_cast<void>(::kamerton::tensorpack::require_tensor_record(
      record, data_type, shape, [] {
        return OptimizerError(
            OptimizerErrorCode::inventory_mismatch,
            "optimizer-state record name, dtype, or shape changed");
      }));
}

[[nodiscard]] std::uint64_t
read_update_count(const shared_tensorpack::TensorPack &pack) {
  const shared_tensorpack::TensorRecord *record = pack.find(update_count_name);
  require_record(record, dtypes::ElementDataType::unsigned64,
                 std::span<const std::uint64_t>{});
  return ::kamerton::tensorpack::serialization::decode_little_endian_u64(
      record->payload());
}
} // namespace kamerton::kokkos::optimizer::inline checkpoint_internal
