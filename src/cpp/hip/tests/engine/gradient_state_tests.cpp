#include "doctest/doctest.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "engine_test_support.hpp"
#include "kamerton/dtypes/finite_validation.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace {
namespace engine = kamerton::hip::engine;
namespace configuration = kamerton::configuration;
namespace dtypes = kamerton::dtypes;
namespace tensorpack = kamerton::tensorpack;
namespace support = engine::test_support;

constexpr tensorpack::ResourceBudget budget{
    .maximum_file_bytes = 1'000'000U,
    .maximum_tensor_count = 100U,
    .maximum_total_payload_bytes = 1'000'000U,
};

[[nodiscard]] tensorpack::TensorPack
reread(std::span<const tensorpack::TensorRecord> records) {
  const auto bytes = tensorpack::write_tensor_pack(records, budget);
  return tensorpack::read_tensor_pack(
      bytes, tensorpack::hash_tensor_pack(bytes), budget);
}

struct InitializedPack final {
  engine::InitializedEngine owner;
  tensorpack::TensorPack pack;
};

[[nodiscard]] InitializedPack
initialize_state_pack(configuration::NumericDataType compute_data_type) {
  auto owner =
      engine::initialize(support::tiny_graph_configuration(compute_data_type),
                         support::initialization(0U));
  const auto dumped = engine::dump_state(owner);
  auto pack = tensorpack::read_tensor_pack(dumped.bytes(),
                                           dumped.artifact().sha256(), budget);
  return {std::move(owner), std::move(pack)};
}

TEST_CASE(
    "Should restore complete finite gradient words under the authenticated "
    "source generation when an authenticated gradient snapshot is restored") {
  // Given: the explicit source-state and input fixtures declared for this case.

  for (const auto dtype : {configuration::NumericDataType::fp32,
                           configuration::NumericDataType::bf16}) {
    // When: engine::initialize exercises the stated case inputs.
    const auto [owner, pack] = initialize_state_pack(dtype);
    // Gradient values are arbitrary finite FP32 words, independently of the
    // graph dtype.
    const auto restored =
        engine::load_gradient_state(owner.parameter_registry(), pack);
    // Then: the checks verify restore complete finite gradient words under the
    // authenticated source generation.
    CHECK(restored.source_parameter_generation_identity() ==
          owner.parameter_generation_identity());
    REQUIRE(restored.entries().size() ==
            owner.parameter_registry().entries().size());
    for (const auto &parameter : owner.parameter_registry().entries()) {
      const auto *gradient = restored.find(parameter.canonical_name());
      REQUIRE(gradient != nullptr);
      CHECK(gradient->tensor().shape() == parameter.shape());
      CHECK(std::ranges::equal(gradient->tensor().values(),
                               parameter.tensor().values()));
    }
  }
}

TEST_CASE("Should refuse authenticated gradient inventories with substituted "
          "roster dtype or shape when an authenticated snapshot substitutes "
          "its roster, dtype or shape") {
  // Given: the explicit source-state and input fixtures declared for this case.

  // When: engine::initialize exercises the stated case inputs.
  // Then: the checks verify refuse authenticated gradient inventories with
  // substituted roster dtype or shape.
  const auto [owner, pack] =
      initialize_state_pack(configuration::NumericDataType::fp32);
  for (unsigned mutation = 0U; mutation < 4U; ++mutation) {
    std::vector<tensorpack::TensorRecord> records(pack.records().begin(),
                                                  pack.records().end());
    const auto &first = pack.records().front();
    if (mutation == 0U) {
      records.pop_back();
    } else {
      records.front() = tensorpack::TensorRecord(
          mutation == 1U ? "unrelated" : first.name(),
          mutation == 2U ? dtypes::ElementDataType::unsigned32
                         : first.element_data_type(),
          mutation == 3U ? std::vector<std::uint64_t>{first.element_count()}
                         : std::vector<std::uint64_t>(first.shape().begin(),
                                                      first.shape().end()),
          std::vector<std::byte>(first.payload().begin(),
                                 first.payload().end()));
    }
    const auto changed = reread(records);
    support::expect_engine_error(
        [&] {
          static_cast<void>(
              engine::load_gradient_state(owner.parameter_registry(), changed));
        },
        engine::EngineErrorCode::gradient_inventory_mismatch,
        "gradient snapshot admitted a substituted inventory");
  }
}

TEST_CASE(
    "Should reject nonfinite gradient words and retain signed zero exactly "
    "when the gradient payload contains nonfinite words or signed zero") {
  // Given: the explicit source-state and input fixtures declared for this case.

  // When: engine::initialize exercises the stated case inputs.
  const auto [owner, pack] =
      initialize_state_pack(configuration::NumericDataType::fp32);
  for (const auto bits : {0x7f800000U, 0x7fc00001U, 0x80000000U}) {
    std::vector<tensorpack::TensorRecord> records(pack.records().begin(),
                                                  pack.records().end());
    const auto &first = pack.records().front();
    std::vector<std::byte> payload(first.payload().begin(),
                                   first.payload().end());
    for (unsigned offset = 0U; offset < 4U; ++offset) {
      payload[offset] = static_cast<std::byte>((bits >> (offset * 8U)) & 0xffU);
    }
    records.front() = tensorpack::TensorRecord(
        first.name(), first.element_data_type(),
        std::vector<std::uint64_t>(first.shape().begin(), first.shape().end()),
        std::move(payload));
    const auto changed = reread(records);
    if (bits == 0x80000000U) {
      const auto restored =
          engine::load_gradient_state(owner.parameter_registry(), changed);
      // Then: the checks verify reject nonfinite gradient words and retain
      // signed zero exactly.
      CHECK(std::bit_cast<std::uint32_t>(
                restored.find(first.name())->tensor().values().front()) ==
            bits);
    } else {
      CHECK_THROWS_AS(static_cast<void>(engine::load_gradient_state(
                          owner.parameter_registry(), changed)),
                      dtypes::NonFiniteError);
    }
  }
}

} // namespace
