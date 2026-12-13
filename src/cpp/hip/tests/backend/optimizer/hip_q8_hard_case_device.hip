#include "hip_q8_hard_case_device.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "../../../../test/q8_hard_case_test_support.hpp"
#include "backend/hip_device/hip_device_resources.hpp"
#include "optimizer/device_program/hybrid_q8_program.hpp"
#include "optimizer/device_program/reset_program.hpp"
#include "optimizer/optimizer_internal.hpp"

namespace kamerton::hip::backend::q8_hard_case_test {
namespace {

namespace program = optimizer::device_program;
constexpr std::size_t block_size = program::q8_block_elements;
using detail::DeviceBuffer;
using program::HybridQ8Logical;
using program::HybridQ8Scratch;

/** Feeds logical fixture words to the production block encoder unchanged. */
struct FixtureEncodeBlock final {
  using Scratch = HybridQ8Scratch;

  struct Buffers final {
    const float *signed_codebook;
    const float *unsigned_codebook;
    program::Q8MomentInputs moment_inputs;
    program::Q8MomentOutputs moment_outputs;
  };

  const float *values;
  bool signed_moment;
  Buffers buffers;
  std::uint64_t element_count;
  std::uint32_t *status;

  [[nodiscard]] __device__ HybridQ8Logical decode_and_transition(
      std::uint64_t, std::uint64_t element, const HybridQ8Scratch &) const {
    const float value = values[element];
    return {
        .first_moment = signed_moment ? value : 0.0F,
        .second_moment = signed_moment ? 0.0F : value,
        .active = true,
    };
  }

  __device__ void operator()(std::uint64_t block, std::uint32_t lane,
                             HybridQ8Scratch &scratch) const {
    program::transition_q8_block(*this, block, lane, scratch);
  }
};

/** Observes the production reset decoder before any re-encoding can run. */
struct FixtureDecodeBlock final {
  using Scratch = HybridQ8Scratch;

  program::ResetHybridQ8Block reset;
  bool signed_moment;
  float *decoded;

  __device__ void operator()(std::uint64_t block, std::uint32_t lane,
                             HybridQ8Scratch &scratch) const {
    scratch.signed_codebook[lane] = reset.buffers.signed_codebook[lane];
    scratch.unsigned_codebook[lane] = reset.buffers.unsigned_codebook[lane];
    __syncthreads();
    const auto logical = reset.decode_and_transition(block, lane, scratch);
    decoded[lane] =
        signed_moment ? logical.first_moment : logical.second_moment;
  }
};

struct MomentBuffers final {
  DeviceBuffer<std::uint8_t> code{block_size};
  DeviceBuffer<float> scale{1U};
};

struct CodebookBuffers final {
  DeviceBuffer<float> signed_book{program::q8_codebook_entries};
  DeviceBuffer<float> unsigned_book{program::q8_codebook_entries};

  void upload(hipStream_t stream) {
    using Kind = optimizer::OptimizerMomentKind;
    signed_book.upload(optimizer::detail::q8_codebook(Kind::first), stream);
    unsigned_book.upload(optimizer::detail::q8_codebook(Kind::second), stream);
  }
};

} // namespace

DeviceResult
run_device_hard_case(const kamerton::test::q8_hard_cases::HardCase &hard_case,
                     hipStream_t stream) {
  const bool signed_moment =
      static_cast<optimizer::OptimizerMomentKind>(hard_case.kind) ==
      optimizer::OptimizerMomentKind::first;
  CodebookBuffers codebook_buffers;
  codebook_buffers.upload(stream);
  MomentBuffers first;
  MomentBuffers second;
  auto &tested_moment = signed_moment ? first : second;
  DeviceBuffer<float> values(block_size);
  DeviceBuffer<std::uint32_t> status(1U);
  status.zero(stream, "zero fixture device status");

  // Keep the upload sources alive through stream completion below.
  std::array<float, block_size> input{};
  const std::array<float, 1U> fixture_scale{
      std::bit_cast<float>(hard_case.expected_scale_word)};
  if (hard_case.is_encode) {
    for (std::size_t index = 0U; index < input.size(); ++index) {
      input[index] = std::bit_cast<float>(hard_case.input_words[index]);
    }
    values.upload(input, stream);
    const FixtureEncodeBlock encode{
        .values = values.data(),
        .signed_moment = signed_moment,
        .buffers =
            {
                .signed_codebook = codebook_buffers.signed_book.data(),
                .unsigned_codebook = codebook_buffers.unsigned_book.data(),
                .moment_inputs = {}, // Every fixture lane is active.
                .moment_outputs = {first.code.data(), first.scale.data(),
                                   second.code.data(), second.scale.data()},
            },
        .element_count = block_size,
        .status = status.data(),
    };
    program::run_block_program<<<1U, block_size, 0U, stream>>>(encode);
    detail::require_hip(hipGetLastError(), "launch fixture block encoder");
  } else {
    tested_moment.code.upload(hard_case.expected_codes, stream);
    tested_moment.scale.upload(fixture_scale, stream);
    values.zero(stream, "zero fixture parameters");
  }

  DeviceBuffer<std::uint8_t> selected(block_size);
  DeviceBuffer<float> next_parameter(block_size);
  DeviceBuffer<float> decoded(block_size);
  selected.zero(stream, "leave every fixture moment unselected");
  const auto *codes = tested_moment.code.data();
  const auto *scale = tested_moment.scale.data();
  const FixtureDecodeBlock decode{
      .reset =
          {
              .buffers =
                  {
                      .parameter = values.data(),
                      .material = nullptr, // No lane is selected.
                      .moment_inputs = {codes, scale, codes, scale},
                      .selected = selected.data(),
                      .signed_codebook = codebook_buffers.signed_book.data(),
                      .unsigned_codebook =
                          codebook_buffers.unsigned_book.data(),
                      .next_parameter = next_parameter.data(),
                      .moment_outputs = {},
                  },
              .element_count = block_size,
              .status = status.data(),
          },
      .signed_moment = signed_moment,
      .decoded = decoded.data(),
  };
  program::run_block_program<<<1U, block_size, 0U, stream>>>(decode);
  detail::require_hip(hipGetLastError(), "launch fixture block decoder");

  DeviceResult result{
      .codes = std::vector<std::uint8_t>(block_size),
      .scale = 0.0F,
      .decoded = std::vector<float>(block_size),
      .status = 0U,
  };
  tested_moment.code.download(result.codes, stream);
  tested_moment.scale.download(std::span<float>(&result.scale, 1U), stream);
  decoded.download(result.decoded, stream);
  status.download(std::span<std::uint32_t>(&result.status, 1U), stream);
  detail::require_hip(hipStreamSynchronize(stream), "complete Q8 hard case");
  return result;
}

} // namespace kamerton::hip::backend::q8_hard_case_test
