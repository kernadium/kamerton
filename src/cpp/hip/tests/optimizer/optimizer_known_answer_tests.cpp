#include "doctest/doctest.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "kamerton/cryptography/sha256.hpp"
#include "optimizer_state_test_support.hpp"
#include "wide_optimizer_fixture_support.hpp"

namespace {

using namespace kamerton::hip::optimizer::optimizer_state_test_support;

TEST_CASE("Should match independent partial-block payloads when hybrid AdamW "
          "creates fresh state") {
  // Given: five q8 matrices with one-element final blocks.
  const auto config = canonical_fixture(true);
  const auto initialized =
      engine::initialize(config, support::initialization(19U));
  const auto original = canonical_parameters(initialized.parameter_registry());
  // When: fresh hybrid optimizer state is materialized on host.
  const auto state = optimizer::create_state(config, original);
  // Then: all five q8 matrices and fresh cohort products match the canonical
  // independent literal digests (two-step device KATs live in
  // hip_optimizer_route_tests.cpp).
  std::size_t q8_matrices = 0U;
  for (const auto &entry : state.parameter_states()) {
    CAPTURE(entry.canonical_name());
    if (std::holds_alternative<optimizer::Q8MomentStorage>(
            entry.first_moment())) {
      ++q8_matrices;
      const auto &first =
          std::get<optimizer::Q8MomentStorage>(entry.first_moment());
      const auto &second =
          std::get<optimizer::Q8MomentStorage>(entry.second_moment());
      support::expect(first.moment_scale().size() == 17U,
                      "optimizer known answer mismatch");
      support::expect(kamerton::cryptography::sha256_hex(
                          std::as_bytes(first.moment_code())) ==
                          "43895bf0b037244730b845c1f030e974fb957e3a58ae5c5efb9a"
                          "9b50d167dc11",
                      "optimizer known answer mismatch");
      support::expect(kamerton::cryptography::sha256_hex(
                          std::as_bytes(second.moment_code())) ==
                          "b587fa297299ce9c602e58292b51379402bf7b1074f6b18679c2"
                          "fb871c917ca8",
                      "optimizer known answer mismatch");
      support::expect(word_digest(first.moment_scale()) ==
                          "1751ac12e70e15b4f76c16775cd329ae55973b612521dab2de82"
                          "8a5cdb6c8ab3",
                      "optimizer known answer mismatch");
    }
  }
  support::expect(q8_matrices == 5U, "optimizer known answer mismatch");
  support::expect(
      word_digest(state.cohort_ages().first_beta_product()) ==
          "3ae677fafdcd1ab2e170f7e30706d8d8ddf56404a363484958557ce31caadfc4",
      "optimizer known answer mismatch");
}

TEST_CASE("Should preserve producer q8 scale and code bytes when public state "
          "is persisted") {
  // Given: a structurally lawful negative-only maximum and a subnormal partial
  // block.
  const auto config = canonical_fixture(true);
  const auto initialized =
      engine::initialize(config, support::initialization(19U));
  const auto &registry = initialized.parameter_registry();
  const auto state = optimizer::create_state(config, registry);
  std::vector<optimizer::OptimizerParameterState> entries;
  for (const auto &entry : state.parameter_states()) {
    if (entry.canonical_name() == output_weight) {
      std::vector<std::uint8_t> codes(4097U, 127U);
      std::vector<float> scales(17U, 0.0F);
      codes[0U] = 0U;
      scales[0U] = 1.0F;
      codes.back() = 255U;
      scales.back() = std::bit_cast<float>(0x4fU);
      entries.push_back(optimizer::detail::OptimizerStateAccess::parameter(
          entry.canonical_name(),
          optimizer::detail::OptimizerStateAccess::q8(
              std::move(codes), std::move(scales),
              registry.find(output_weight)->shape()),
          entry.second_moment()));
    } else {
      entries.push_back(entry);
    }
  }
  const auto seeded = optimizer::detail::OptimizerStateAccess::state(
      state.optimizer_variant(), std::move(entries), state.cohort_ages(),
      engine::ParameterGenerationIdentity(
          registry.generation_identity().value()),
      state.configuration_sha256(), state.compatibility());
  const optimizer::OptimizerStateAndLedger candidate(
      seeded,
      optimizer::NeuronResetGenerationLedger::root(std::string(64U, '3')));
  // When: the existing public dumper and loader validate and retain this state.
  const auto dump = optimizer::dump_state(config, registry, candidate);
  const auto loaded = optimizer::load_state(config, registry, dump.payloads(),
                                            dump.descriptor_identity());
  const auto replay = optimizer::dump_state(config, registry, loaded);
  // Then: original producer scales and all three artifact members survive
  // byte-for-byte.
  const auto &moment = std::get<optimizer::Q8MomentStorage>(
      parameter_state(loaded.optimizer_state(), output_weight).first_moment());
  support::expect(std::bit_cast<std::uint32_t>(moment.moment_scale()[0U]) ==
                      0x3f80'0000U,
                  "optimizer known answer mismatch");
  support::expect(std::bit_cast<std::uint32_t>(moment.moment_scale().back()) ==
                      0x4fU,
                  "optimizer known answer mismatch");
  support::expect(moment.moment_code()[0U] == 0U,
                  "optimizer known answer mismatch");
  support::expect(std::ranges::equal(dump.payloads().descriptor_bytes(),
                                     replay.payloads().descriptor_bytes()),
                  "optimizer known answer mismatch");
  support::expect(
      std::ranges::equal(dump.payloads().state_tensorpack_bytes(),
                         replay.payloads().state_tensorpack_bytes()),
      "optimizer known answer mismatch");
  support::expect(std::ranges::equal(
                      dump.payloads().neuron_reset_generation_ledger_bytes(),
                      replay.payloads().neuron_reset_generation_ledger_bytes()),
                  "optimizer known answer mismatch");
}

TEST_CASE("Should match kamerton_canonical wide initial parameter and state "
          "digests when host creates fresh wide optimizer state") {
  // Given: the shared 64x64/65x64 two-block wide fixture and canonical init
  // digests for both optimizer variants.
  for (const auto &row : wide_canonical_digests) {
    const auto config = wide_fixture(row.variant);
    const auto owner = engine::initialize(config, support::initialization(23U));
    // When: fresh state is materialized and serialized to TensorPack.
    const auto state =
        optimizer::create_state(config, owner.parameter_registry());
    // Then: both parameter fingerprint and serialized TensorPack SHA-256 equal
    // kamerton_canonical byte for byte.
    CHECK(owner.parameter_registry().fingerprint_sha256() ==
          row.init_parameter_fp);
    CHECK(kamerton::cryptography::sha256_hex(optimizer::dump_state_tensorpack(
              config, owner.parameter_registry(), state)) == row.init_state_tp);
  }
}

} // namespace
