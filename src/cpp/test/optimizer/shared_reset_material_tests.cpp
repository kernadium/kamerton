#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/semantic_versions.hpp"
#include "kamerton/contracts/optimizer_reset.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "optimizer_test_support.hpp"

namespace {

namespace config = kamerton::configuration;
namespace reset_contract = kamerton::contracts::optimizer_reset;
namespace repr = kamerton::optimizer::representation;
using kamerton::optimizer::test_support::expect_artifact_error;

[[nodiscard]] reset_contract::TensorMaterial
make_tensor(std::string name, reset_contract::TensorAxis axis,
            std::uint64_t fixed_index, std::span<const float> values) {
  std::vector<std::byte> payload =
      kamerton::tensorpack::serialization::encode_little_endian_binary32(
          values);
  std::string digest = kamerton::cryptography::sha256_hex(payload);
  return {
      .parameter_name = std::move(name),
      .axis = axis,
      .fixed_index = fixed_index,
      .extent = static_cast<std::uint64_t>(values.size()),
      .payload = std::move(payload),
      .payload_sha256 = std::move(digest),
  };
}

[[nodiscard]] reset_contract::MaterialRequest
make_valid_request(std::vector<reset_contract::Selection> selections) {
  return {
      .configuration_identity =
          std::string(reset_contract::configuration_identity),
      .configuration_sha256 = std::string(64U, 'a'),
      .current_parameter_generation_id = std::string(64U, 'b'),
      .parameter_seed_identity = "0x0000000000000001",
      .initialization_lineage_identity_sha256 = std::string(64U, 'c'),
      .selections = std::move(selections),
      .prng_semantics_id = config::optimizer_reset_prng_semantics_id(),
  };
}

[[nodiscard]] reset_contract::SliceMaterial
make_valid_slice(const reset_contract::Selection &selection,
                 const std::array<float, 3U> &bases) {
  const std::string prefix = "blocks.00000000.";
  const std::array<float, 2U> up_vals{bases[0U], bases[0U] + 0.5F};
  const std::array<float, 2U> gate_vals{bases[1U], bases[1U] + 0.5F};
  const std::array<float, 2U> down_vals{bases[2U], bases[2U] + 0.5F};
  return {
      .selection = selection,
      .up_projection_row = make_tensor(
          prefix + "up_projection.weight", reset_contract::TensorAxis::row,
          selection.coordinate.intermediate_index, up_vals),
      .gate_projection_row = make_tensor(
          prefix + "gate_projection.weight", reset_contract::TensorAxis::row,
          selection.coordinate.intermediate_index, gate_vals),
      .down_projection_column = make_tensor(
          prefix + "down_projection.weight", reset_contract::TensorAxis::column,
          selection.coordinate.intermediate_index, down_vals),
  };
}

TEST_CASE("Should authenticate reset material slices when provider authority "
          "and bindings are verified") {
  // Given: a 1-block model (model_width=2, intermediate_width=3) where
  // block 0 intermediate cohorts occupy ordinals 4, 5, 6.
  const config::ModelConfiguration model(2, 2, 3, 1, 2, false, 1e-6);
  const reset_contract::Selection s0{
      .coordinate = {.block_number = 0U, .intermediate_index = 0U},
      .update_cohort_ordinal = 4U,
      .neuron_reset_generation = 1U,
  };
  const reset_contract::Selection s1{
      .coordinate = {.block_number = 0U, .intermediate_index = 2U},
      .update_cohort_ordinal = 6U,
      .neuron_reset_generation = 2U,
  };
  const auto request = make_valid_request({s0, s1});
  const reset_contract::MaterialResult valid_result{
      .request = request,
      .provider_identity =
          std::string(reset_contract::material_provider_identity),
      .seed_identity = request.parameter_seed_identity,
      .route_identity = std::string(reset_contract::material_route_identity),
      .initialization_lineage_identity_sha256 =
          request.initialization_lineage_identity_sha256,
      .slices =
          {
              make_valid_slice(s0, {1.0F, 2.0F, 3.0F}),
              make_valid_slice(s1, {4.0F, 5.0F, 6.0F}),
          },
  };

  // When: valid material is authenticated.
  const auto decoded =
      repr::authenticate_reset_material(model, request, valid_result);

  // Then: exact selection metadata and FP32 payload slices are preserved.
  REQUIRE(decoded.size() == 2U);
  CHECK(decoded[0U].selection == s0);
  CHECK(decoded[0U].up_projection_row == std::vector<float>{1.0F, 1.5F});
  CHECK(decoded[0U].gate_projection_row == std::vector<float>{2.0F, 2.5F});
  CHECK(decoded[0U].down_projection_column == std::vector<float>{3.0F, 3.5F});
  CHECK(decoded[1U].selection == s1);
  CHECK(decoded[1U].down_projection_column == std::vector<float>{6.0F, 6.5F});

  // Refusal 1: request authority defect (empty selections).
  const auto empty_request = make_valid_request({});
  expect_artifact_error(
      [&] { repr::validate_reset_material_request(model, empty_request); },
      repr::ArtifactErrorCode::invalid_artifact,
      "reset material request authority changed");

  // Refusal 2: wrong OPT-AGE-001 cohort ordinal or non-ascending selections.
  reset_contract::Selection bad_cohort = s0;
  bad_cohort.update_cohort_ordinal = 5U;
  expect_artifact_error(
      [&] {
        repr::validate_reset_material_request(model,
                                              make_valid_request({bad_cohort}));
      },
      repr::ArtifactErrorCode::invalid_artifact,
      "reset material selection changed");
  expect_artifact_error(
      [&] {
        repr::validate_reset_material_request(model,
                                              make_valid_request({s1, s0}));
      },
      repr::ArtifactErrorCode::invalid_artifact,
      "reset material selection changed");

  // Refusal 3: altered provider identity or initialization lineage binding.
  auto wrong_provider = valid_result;
  wrong_provider.provider_identity = "kamerton:reset-material-provider:wrong";
  expect_artifact_error(
      [&] {
        static_cast<void>(
            repr::authenticate_reset_material(model, request, wrong_provider));
      },
      repr::ArtifactErrorCode::invalid_artifact,
      "reset material provider binding changed");
  auto wrong_lineage = valid_result;
  wrong_lineage.initialization_lineage_identity_sha256 = std::string(64U, 'd');
  expect_artifact_error(
      [&] {
        static_cast<void>(
            repr::authenticate_reset_material(model, request, wrong_lineage));
      },
      repr::ArtifactErrorCode::invalid_artifact,
      "reset material provider binding changed");

  // Refusal 4: provider selection echo mismatch.
  auto wrong_echo = valid_result;
  wrong_echo.slices[0U].selection = s1;
  expect_artifact_error(
      [&] {
        static_cast<void>(
            repr::authenticate_reset_material(model, request, wrong_echo));
      },
      repr::ArtifactErrorCode::invalid_artifact,
      "reset provider selection echo changed");
}

} // namespace
