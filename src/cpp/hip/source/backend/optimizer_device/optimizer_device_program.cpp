#include "optimizer_device_port_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace kamerton::hip::backend {
namespace {

using ::kamerton::optimizer::representation::q8_block_count;

[[nodiscard]] std::vector<port::ViewShape>
binary32_outputs(std::size_t output_count, std::uint64_t element_count) {
  return std::vector<port::ViewShape>(
      output_count,
      {.element = StorageElement::binary32, .element_count = element_count});
}

[[nodiscard]] std::vector<port::ViewShape>
q8_parameter_outputs(std::uint64_t elements) {
  using enum StorageElement;
  const auto blocks = q8_block_count(elements);
  return {
      {.element = binary32, .element_count = elements},
      {.element = unsigned8, .element_count = elements},
      {.element = binary32, .element_count = blocks},
      {.element = unsigned8, .element_count = elements},
      {.element = binary32, .element_count = blocks},
  };
}

} // namespace

inline namespace optimizer_device_port_internal {

/** Validates the declared typed signature and returns its exact outputs. */
[[nodiscard]] std::vector<port::ViewShape>
// source-exception: rules=SOURCE_FUNCTION_SIZE; reason=One closed optimizer program signature table keeps input validation and declared outputs adjacent for every identity; owner=CPP HIP
declared_outputs(const port::ProgramRequest &request) {
  const auto &inputs = request.inputs;
  const auto require = [&inputs](std::size_t index, StorageElement element,
                                 std::uint64_t count) {
    if (inputs.at(index).shape() !=
        port::ViewShape{.element = element, .element_count = count}) {
      throw DevicePortError(DevicePortErrorCode::signature_mismatch,
                            "optimizer program input " + std::to_string(index) +
                                " differs from its declared signature");
    }
  };
  const auto require_count = [&inputs](std::size_t count) {
    if (inputs.size() != count) {
      throw DevicePortError(DevicePortErrorCode::signature_mismatch,
                            "optimizer program input count differs");
    }
  };
  using enum StorageElement;
  const auto require_binary32_parameter_inputs = [&](std::uint64_t elements) {
    for (std::size_t index = 0U; index < 4U; ++index) {
      require(index, binary32, elements);
    }
  };
  const auto require_q8_parameter_inputs = [&](std::uint64_t elements) {
    const auto blocks = q8_block_count(elements);
    require(0U, binary32, elements);
    require(1U, binary32, elements);
    require(2U, unsigned8, elements);
    require(3U, binary32, blocks);
    require(4U, unsigned8, elements);
    require(5U, binary32, blocks);
  };
  const auto require_cohort_inputs = [&](std::size_t first) {
    const auto cohorts = inputs[first].shape().element_count;
    require(first, binary32, cohorts);
    require(first + 1U, binary32, cohorts);
    require(first + 2U, unsigned8, cohorts);
  };
  const auto require_codebooks = [&](std::size_t first) {
    require(first, binary32, port::q8_codebook_entry_count);
    require(first + 1U, binary32, port::q8_codebook_entry_count);
  };
  switch (request.program) {
  case port::ProgramIdentity::advance_cohort_products:
  case port::ProgramIdentity::reset_cohort_products:
    require_count(3U);
    require_cohort_inputs(0U);
    return binary32_outputs(2U, inputs[0U].shape().element_count);
  case port::ProgramIdentity::update_binary32_moment_parameter: {
    require_count(7U);
    const auto elements = inputs[0U].shape().element_count;
    require_binary32_parameter_inputs(elements);
    require_cohort_inputs(4U);
    return binary32_outputs(3U, elements);
  }
  case port::ProgramIdentity::reset_binary32_moment_parameter: {
    require_count(5U);
    const auto elements = inputs[0U].shape().element_count;
    require_binary32_parameter_inputs(elements);
    require(4U, unsigned8, elements);
    return binary32_outputs(3U, elements);
  }
  case port::ProgramIdentity::update_hybrid_q8_parameter: {
    require_count(11U);
    const auto elements = inputs[0U].shape().element_count;
    require_q8_parameter_inputs(elements);
    require_cohort_inputs(6U);
    require_codebooks(9U);
    return q8_parameter_outputs(elements);
  }
  case port::ProgramIdentity::reset_hybrid_q8_parameter: {
    require_count(9U);
    const auto elements = inputs[0U].shape().element_count;
    require_q8_parameter_inputs(elements);
    require(6U, unsigned8, elements);
    require_codebooks(7U);
    return q8_parameter_outputs(elements);
  }
  }
  throw DevicePortError(DevicePortErrorCode::signature_mismatch,
                        "optimizer program identity is not declared");
}

[[nodiscard]] detail::OptimizerProgramScalars
forwarded_scalars(const port::ProgramScalars &scalars,
                  std::uint64_t cohort_count) {
  static_assert(std::to_underlying(port::CohortIndexKind::flat) == 0U);
  static_assert(std::to_underlying(port::CohortIndexKind::row) == 1U);
  static_assert(std::to_underlying(port::CohortIndexKind::column) == 2U);
  return {
      .learning_rate = scalars.learning_rate,
      .beta_one = scalars.beta_one,
      .beta_two = scalars.beta_two,
      .optimizer_epsilon = scalars.optimizer_epsilon,
      .weight_decay = scalars.weight_decay,
      .decays = scalars.decays ? 1U : 0U,
      .cohort_base = scalars.cohort_layout.base,
      .cohort_columns = scalars.cohort_layout.divisor,
      .cohort_addressing = std::to_underlying(scalars.cohort_layout.kind),
      .cohort_count = cohort_count,
  };
}

} // namespace optimizer_device_port_internal

} // namespace kamerton::hip::backend
