#include "doctest/doctest.h"

#include "kamerton/optimizer/representation/neuron_reset_artifact.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace representation = kamerton::optimizer::representation;
namespace reset = kamerton::contracts::optimizer_reset;

TEST_CASE("Should authenticate neuron reset events when fixed-schema bytes are "
          "decoded") {
  // Given: backend-free represented records, not a centrally authorized reset.
  const std::string identity(64U, 'a');
  const reset::Event event{
      .action_identity_sha256 = identity,
      .initialization_event_identity_sha256 = identity,
      .policy_identity_sha256 = std::nullopt,
      .parameter_seed = "0x0000000000000001",
      .optimizer_variant = "adamw32",
      .selected_slices = {{.selection = {{0U, 1U}, 0U, 1U},
                           .up_projection_row_sha256 = identity,
                           .gate_projection_row_sha256 = identity,
                           .down_projection_column_sha256 = identity}},
      .pre_parameter_generation_id = identity,
      .post_parameter_generation_id = std::string(64U, 'b'),
      .pre_generation_ledger_sha256 = identity,
      .post_generation_ledger_sha256 = std::string(64U, 'c')};
  const auto bytes = representation::encode_event(event);
  // When: the representation codec authenticates and directly parses records.
  const auto decoded = representation::decode_event(
      bytes, bytes.size(), kamerton::tensorpack::hash_tensor_pack(bytes));
  // Then: exact fields survive; engine decision/transition authority is absent.
  CHECK(representation::encode_event(decoded) == bytes);
  CHECK(decoded.selected_slices.front().selection ==
        event.selected_slices.front().selection);
  const auto generation_bytes = representation::encode_event(event, false);
  const std::string generation_text(
      reinterpret_cast<const char *>(generation_bytes.data()),
      generation_bytes.size());
  CHECK(generation_text.find("post_parameter_generation_id") ==
        std::string::npos);
  CHECK(generation_text.find("pre_parameter_generation_id") !=
        std::string::npos);
  CHECK(generation_bytes != bytes);
  CHECK_THROWS_AS(static_cast<void>(representation::decode_event(
                      bytes, bytes.size(), std::string(64U, '0'))),
                  representation::ArtifactError);
}
