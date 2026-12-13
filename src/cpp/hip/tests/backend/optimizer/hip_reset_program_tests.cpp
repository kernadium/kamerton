#include "doctest/doctest.h"

#include "hip_optimizer_program_test_support.hpp"

using namespace kamerton::hip::backend::optimizer_program_test_support;
using namespace kamerton::hip::backend::optimizer_test_support;

namespace {

TEST_CASE("Should reset only selected beta products when cohort ages differ") {
  // Given: independently aged cohorts and an exact selected mask.
  const std::array<float, 3U> first_moment{0.5F, 0.25F, 0.125F};
  const std::array<float, 3U> second_moment{0.75F, 0.5625F, 0.421875F};
  const std::array<std::uint8_t, 3U> selected{0U, 1U, 0U};
  // When: the reset program creates fresh product outputs.
  const auto next =
      run(Program::reset_cohort_products,
          {upload(first_moment), upload(second_moment), upload(selected)},
          product_scalars(0.0F, 0.0F), {binary32(3U), binary32(3U)});
  // Then: selected products are exact one; unselected ages are unchanged.
  REQUIRE(next.status == 0U);
  CHECK(download<float>(next.outputs[0U]) ==
        std::vector<float>{0.5F, 1.0F, 0.125F});
  CHECK(download<float>(next.outputs[1U]) ==
        std::vector<float>{0.75F, 1.0F, 0.421875F});
}

TEST_CASE("Should replace selected parameters and clear moments when binary32 "
          "reset material is admitted") {
  // Given: live values including an unselected negative zero.
  const std::array<float, 3U> parameter{-0.0F, 2.0F, 3.0F};
  const std::array<float, 3U> material{8.0F, -4.0F, 9.0F};
  const std::array<float, 3U> first_moment{0.25F, 0.5F, -0.25F};
  const std::array<float, 3U> second_moment{0.5F, 0.25F, 0.125F};
  const std::array<std::uint8_t, 3U> selected{0U, 1U, 0U};
  const auto source = upload(parameter);
  // When: selected moments reset without an optimizer update.
  const auto next = run(Program::reset_binary32_moment_parameter,
                        {source, upload(material), upload(first_moment),
                         upload(second_moment), upload(selected)},
                        product_scalars(0.0F, 0.0F),
                        {binary32(3U), binary32(3U), binary32(3U)});
  // Then: only the selected element changes and source ownership stays intact.
  REQUIRE(next.status == 0U);
  const std::array<float, 3U> expected{-0.0F, -4.0F, 3.0F};
  CHECK(words(download<float>(next.outputs[0U])) == words(expected));
  CHECK(download<float>(next.outputs[1U]) ==
        std::vector<float>{0.25F, 0.0F, -0.25F});
  CHECK(download<float>(next.outputs[2U]) ==
        std::vector<float>{0.5F, 0.0F, 0.125F});
  CHECK(words(download<float>(source)) == words(parameter));
}

TEST_CASE(
    "Should preserve untouched q8 blocks and reencode partial blocks when "
    "selected rows or columns reset") {
  // Given: a genuinely q8-eligible matrix with a partial final block.
  constexpr std::size_t width = 65U;
  constexpr std::size_t elements = width * width;
  const kamerton::configuration::TensorShape shape(
      std::array<std::uint64_t, 2U>{width, width});
  using Kind = optimizer::OptimizerMomentKind;
  std::vector<float> first_moment(elements);
  std::vector<float> second_moment(elements);
  for (std::size_t index = 0U; index < elements; ++index) {
    first_moment[index] =
        static_cast<float>(static_cast<int>(index % 17U) - 8) / 8.0F;
    second_moment[index] = static_cast<float>(index % 13U) / 8.0F;
  }
  const auto source_first_moment =
      optimizer::detail::encode_q8(Kind::first, first_moment, shape);
  const auto source_second_moment =
      optimizer::detail::encode_q8(Kind::second, second_moment, shape);
  const auto blocks = source_first_moment.moment_scale().size();
  for (const bool column : {false, true}) {
    CAPTURE(column);
    auto logical_first_moment =
        optimizer::detail::decode_q8(Kind::first, source_first_moment);
    auto logical_second_moment =
        optimizer::detail::decode_q8(Kind::second, source_second_moment);
    std::vector<std::uint8_t> selected(elements, 0U);
    std::vector<float> parameter(elements, 1.0F);
    std::vector<float> material(elements, -0.5F);
    auto expected_parameter = parameter;
    for (std::size_t index = 0U; index < elements; ++index) {
      if ((column ? index % width : index / width) == 2U) {
        selected[index] = 1U;
        logical_first_moment[index] = 0.0F;
        logical_second_moment[index] = 0.0F;
        expected_parameter[index] = material[index];
      }
    }
    const auto expected_first_moment = std::get<optimizer::Q8MomentStorage>(
        optimizer::detail::store_moment(Kind::first, source_first_moment,
                                        logical_first_moment, shape, selected));
    const auto expected_second_moment =
        std::get<optimizer::Q8MomentStorage>(optimizer::detail::store_moment(
            Kind::second, source_second_moment, logical_second_moment, shape,
            selected));
    // When: device reset consumes the same encoded state and selection.
    const auto next =
        run(Program::reset_hybrid_q8_parameter,
            {upload(parameter), upload(material),
             upload(source_first_moment.moment_code()),
             upload(source_first_moment.moment_scale()),
             upload(source_second_moment.moment_code()),
             upload(source_second_moment.moment_scale()), upload(selected),
             upload(optimizer::detail::q8_codebook(Kind::first)),
             upload(optimizer::detail::q8_codebook(Kind::second))},
            product_scalars(0.0F, 0.0F),
            {binary32(elements), unsigned8(elements), binary32(blocks),
             unsigned8(elements), binary32(blocks)});
    // Then: all codes/scales equal the existing host reset codec, including
    // byte-preserved unselected blocks and the tail; material is exact.
    REQUIRE(next.status == 0U);
    CHECK(words(download<float>(next.outputs[0U])) ==
          words(expected_parameter));
    CHECK(std::ranges::equal(download<std::uint8_t>(next.outputs[1U]),
                             expected_first_moment.moment_code()));
    CHECK(words(download<float>(next.outputs[2U])) ==
          words(expected_first_moment.moment_scale()));
    CHECK(std::ranges::equal(download<std::uint8_t>(next.outputs[3U]),
                             expected_second_moment.moment_code()));
    CHECK(words(download<float>(next.outputs[4U])) ==
          words(expected_second_moment.moment_scale()));
  }
}

} // namespace
