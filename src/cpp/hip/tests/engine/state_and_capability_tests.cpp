#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engine_test_support.hpp"
#include "kamerton/determinism/strict_scalar_math.hpp"
#include "kamerton/hip/engine/engine.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

namespace engine = kamerton::hip::engine;
namespace support = kamerton::hip::engine::test_support;
namespace tensorpack = kamerton::tensorpack;
namespace dtypes = kamerton::dtypes;

namespace {

[[nodiscard]] tensorpack::ResourceBudget broad_test_budget() {
  return tensorpack::ResourceBudget{
      .maximum_file_bytes = 1'000'000U,
      .maximum_tensor_count = 100U,
      .maximum_total_payload_bytes = 1'000'000U,
  };
}

struct LoadStateRefusalFixture final {
  engine::InitializedEngine target;
  engine::EngineStateDump source_dump;
  std::string retained_generation;

  LoadStateRefusalFixture()
      : target(engine::initialize(support::tiny_configuration(),
                                  support::initialization(5U))),
        source_dump(engine::dump_state(engine::initialize(
            support::tiny_configuration(), support::initialization(0U)))),
        retained_generation(target.parameter_generation_identity().value()) {}

  void expect_refusal(std::span<const std::byte> payload,
                      const engine::EngineStateArtifact &artifact,
                      engine::EngineErrorCode code,
                      std::string_view refusal_message,
                      std::string_view retained_message) {
    support::expect_engine_error(
        [&] { engine::load_state(target, payload, artifact); }, code,
        refusal_message);
    support::expect(target.parameter_generation_identity().value() ==
                        retained_generation,
                    retained_message);
  }
};

TEST_CASE("Should reproduce identical bytes when state is dumped and loaded") {
  // Given: independently initialized source and target engines.
  const auto source = engine::initialize(support::tiny_configuration(),
                                         support::initialization(0U));
  engine::InitializedEngine target = engine::initialize(
      support::tiny_configuration(), support::initialization(5U));
  const engine::EngineStateDump source_dump = engine::dump_state(source);
  support::expect(source.parameter_generation_identity() !=
                      target.parameter_generation_identity(),
                  "test engines unexpectedly share a generation");

  // When: the target authenticates and adopts the complete source state.
  engine::load_state(target, source_dump.bytes(), source_dump.artifact());
  const engine::EngineStateDump target_dump = engine::dump_state(target);

  // Then: generation identity, exact TensorPack bytes, and digest are inverse.
  support::expect(target.parameter_generation_identity() ==
                      source.parameter_generation_identity(),
                  "loaded parameter generation changed");
  support::expect(std::ranges::equal(target_dump.bytes(), source_dump.bytes()),
                  "state dump/load did not reproduce exact bytes");
  support::expect(target_dump.artifact().sha256() ==
                      source_dump.artifact().sha256(),
                  "state dump/load digest changed");
}

TEST_CASE("Should preserve live state when artifact extent is false") {
  // Given: a live target and valid source bytes paired with a false extent.
  LoadStateRefusalFixture fixture;
  const auto &source_artifact = fixture.source_dump.artifact();
  const engine::EngineStateArtifact false_extent(
      source_artifact.byte_count() + 1U, source_artifact.sha256(),
      source_artifact.parameter_generation_identity(),
      source_artifact.parameter_fingerprint_sha256());

  // When: load_state checks the outer extent before hashing or decoding.
  // Then: it returns the typed refusal and leaves the live owner untouched.
  fixture.expect_refusal(fixture.source_dump.bytes(), false_extent,
                         engine::EngineErrorCode::artifact_byte_count_mismatch,
                         "false state extent did not receive the exact refusal",
                         "failed state extent mutated the live engine");
}

TEST_CASE("Should preserve live state when parameter fingerprint is false") {
  // Given: authentic source bytes whose authority declares a false fingerprint.
  LoadStateRefusalFixture fixture;
  const auto &source_artifact = fixture.source_dump.artifact();
  const engine::EngineStateArtifact false_fingerprint(
      source_artifact.byte_count(), source_artifact.sha256(),
      source_artifact.parameter_generation_identity(), std::string(64U, '0'));

  // When: complete bytes authenticate but their values are re-fingerprinted.
  // Then: the mismatch is typed and the previous live generation survives.
  fixture.expect_refusal(
      fixture.source_dump.bytes(), false_fingerprint,
      engine::EngineErrorCode::parameter_generation_mismatch,
      "false parameter fingerprint did not receive the exact refusal",
      "failed fingerprint authentication mutated the live engine");
}

TEST_CASE("Should preserve live state when tensorpack digest is false") {
  // Given: valid source bytes and a canonical but false complete-file digest.
  LoadStateRefusalFixture fixture;
  const auto &source_artifact = fixture.source_dump.artifact();
  std::string false_sha256 = source_artifact.sha256();
  false_sha256.front() = false_sha256.front() == '0' ? '1' : '0';
  const engine::EngineStateArtifact false_digest(
      source_artifact.byte_count(), std::move(false_sha256),
      source_artifact.parameter_generation_identity(),
      source_artifact.parameter_fingerprint_sha256());

  // When: load_state performs complete-file authentication.
  // Then: TensorPack refuses and no candidate reaches the live engine.
  fixture.expect_refusal(
      fixture.source_dump.bytes(), false_digest,
      engine::EngineErrorCode::tensorpack_refused,
      "false state digest did not receive the TensorPack refusal",
      "failed state digest mutated the live engine");
}

TEST_CASE("Should preserve live state when tensor inventory has wrong dtype") {
  // Given: authentic canonical TensorPack bytes with one binary16 parameter.
  LoadStateRefusalFixture fixture;
  const auto &source_artifact = fixture.source_dump.artifact();
  const tensorpack::TensorPack source_pack = tensorpack::read_tensor_pack(
      fixture.source_dump.bytes(), source_artifact.sha256(),
      broad_test_budget());
  std::vector<tensorpack::TensorRecord> records(source_pack.records().begin(),
                                                source_pack.records().end());
  const tensorpack::TensorRecord &first = records.front();
  records.front() = tensorpack::TensorRecord(
      first.name(), dtypes::ElementDataType::binary16,
      std::vector<std::uint64_t>(first.shape().begin(), first.shape().end()),
      std::vector<std::byte>(2U, std::byte{0}));
  const std::vector<std::byte> mutated_bytes =
      tensorpack::write_tensor_pack(records, broad_test_budget());
  const engine::EngineStateArtifact mutated_artifact(
      static_cast<std::uint64_t>(mutated_bytes.size()),
      tensorpack::hash_tensor_pack(mutated_bytes),
      source_artifact.parameter_generation_identity(),
      source_artifact.parameter_fingerprint_sha256());

  // When: load_state authenticates the complete file and checks its inventory.
  // Then: wrong dtype is refused before adoption and live state is unchanged.
  fixture.expect_refusal(
      mutated_bytes, mutated_artifact,
      engine::EngineErrorCode::parameter_inventory_mismatch,
      "wrong state dtype did not receive the inventory refusal",
      "wrong state dtype mutated the live engine");
}

TEST_CASE("Should advertise no CPU route when backend-free capabilities are "
          "queried") {
  // Given: the ARCH-001 facade exposes no public CPU routes.
  // When: its backend-free snapshot is queried without GPU observations.
  const auto observed = engine::query_capabilities();
  // Then: neither host availability nor any runtime GPU fact is invented.
  CHECK_FALSE(observed.strict_scalar_semantics_supported());
  CHECK(observed.strict_scalar_provider_identity().empty());
  const auto &data_types = observed.data_type_capabilities();
  CHECK(data_types[0U].element_data_type() ==
        dtypes::ElementDataType::bfloat16);
  CHECK(data_types[1U].element_data_type() ==
        dtypes::ElementDataType::binary32);
  for (const auto &capability : data_types) {
    CHECK(capability.type_present() ==
          kamerton::contracts::CapabilityAnswer::not_claimed);
    CHECK(capability.library_accelerated() ==
          kamerton::contracts::CapabilityAnswer::not_claimed);
    CHECK(capability.native_matrix_core_on_this_device() ==
          kamerton::contracts::CapabilityAnswer::not_claimed);
  }
  CHECK_FALSE(engine::CapabilitySnapshot::runtime_topology_exposed());
  CHECK_FALSE(engine::CapabilitySnapshot::vector_instruction_route_present());
  CHECK_FALSE(engine::CapabilitySnapshot::
                  software_managed_shared_memory_route_present());
}

TEST_CASE(
    "Should refuse noncanonical text when state artifact is constructed") {
  // Given: a valid generation identity and uppercase state SHA-256.
  const engine::ParameterGenerationIdentity generation(std::string(64U, '0'));

  // When: the artifact identity boundary validates the digest spelling.
  // Then: uppercase is refused with the exact typed code.
  support::expect_engine_error(
      [&generation] {
        static_cast<void>(engine::EngineStateArtifact(
            0U, std::string(64U, 'A'), generation, std::string(64U, '0')));
      },
      engine::EngineErrorCode::invalid_state_sha256,
      "uppercase state SHA-256 was admitted");
}

} // namespace
