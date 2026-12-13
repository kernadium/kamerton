#include "doctest/doctest.h"

#include <set>

// The optimizer-host device route (device_step.hpp) over the typed port:
// independent canonical KATs, freeze/age invariants, bitwise repeatability,
// and refusals.

#include "hip_optimizer_route_test_support.hpp"
#include "kamerton/tensorpack/serialization.hpp"
#include "kamerton/tensorpack/tensorpack.hpp"

using namespace kamerton::hip::backend::optimizer_route_test_support;
using namespace kamerton::hip::backend::optimizer_test_support;
using namespace kamerton::hip::optimizer::optimizer_state_test_support;
namespace route_support = kamerton::hip::backend::optimizer_route_test_support;

namespace {

TEST_CASE("Should publish the canonical scalar AdamW32 words when the device "
          "route takes two steps") {
  // Given: the canonical matrix-decay and bias-no-decay scalar fixture.
  const auto config =
      canonical_fixture(false, configuration::OptimizerVariant::adamw32);
  const auto initialized =
      engine::initialize(config, support::initialization(19U));
  const auto original =
      canonical_parameters(initialized.parameter_registry(), true);
  const auto state = optimizer::create_state(config, original);
  const optimizer::OptimizerFreezeSelection none({});
  // When: each device step consumes the preceding published state.
  const auto first = device_step(
      config, step_content(), original,
      canonical_gradients(original, 0.5F, first_pattern, -0.25F), state, none);
  const auto second =
      device_step(config, step_content(), first.parameter_registry(),
                  canonical_gradients(first.parameter_registry(), -0.125F,
                                      second_pattern, 0.75F),
                  first.optimizer_state(), none);
  // Then: the independent canonical words of optimizer_known_answer_tests.
  CHECK(std::bit_cast<std::uint32_t>(parameter_word(
            first.parameter_registry(), output_weight)) == 0x3f7d'2f1bU);
  CHECK(std::bit_cast<std::uint32_t>(parameter_word(
            second.parameter_registry(), output_weight)) == 0x3f7b'baa0U);
  CHECK(std::bit_cast<std::uint32_t>(parameter_word(
            second.parameter_registry(), output_bias)) == 0x3f80'a5beU);
  CHECK(first_moment_words(second.optimizer_state(), output_weight) ==
        std::array<std::uint32_t, 2U>{0x3d05'1ebaU, 0x398b'2192U});
  CHECK(first_moment_words(second.optimizer_state(), output_bias) ==
        std::array<std::uint32_t, 2U>{0x3d57'0a41U, 0x3a23'd24eU});
}

TEST_CASE("Should publish the canonical hybrid partial-block digests when the "
          "device route takes two steps") {
  // Given: five 17x241 q8 matrices with one-element final blocks.
  const auto config = canonical_fixture(
      true, configuration::OptimizerVariant::hybrid_blockwise_adamw8bit);
  const auto initialized =
      engine::initialize(config, support::initialization(19U));
  const auto original = canonical_parameters(initialized.parameter_registry());
  const auto state = optimizer::create_state(config, original);
  const optimizer::OptimizerFreezeSelection none({});
  // When: decoded step-one storage feeds step two.
  const auto first = device_step(
      config, step_content(), original,
      canonical_gradients(original, -0.333F, first_pattern), state, none);
  const auto second = device_step(
      config, step_content(), first.parameter_registry(),
      canonical_gradients(first.parameter_registry(), 0.222F, second_pattern),
      first.optimizer_state(), none);
  // Then: the canonical independent literal digests.
  CHECK(
      word_digest(
          first.parameter_registry().find(output_weight)->tensor().values()) ==
      "6248ba233de3c13bf02e5e17a5f6d0591dadc0f23eee4f7e2a7c02b900dd2b55");
  CHECK(
      word_digest(
          second.parameter_registry().find(output_weight)->tensor().values()) ==
      "fbc233a6183e2d8efb4ea172232b473e90d32aadc7ca2d1dc4d072e97f5fbfa3");
  const auto &moments =
      parameter_state(second.optimizer_state(), output_weight);
  const auto &first_moment =
      std::get<optimizer::Q8MomentStorage>(moments.first_moment());
  const auto &second_moment =
      std::get<optimizer::Q8MomentStorage>(moments.second_moment());
  CHECK(code_digest(first_moment.moment_code()) ==
        "766c0f1efca31e59a9e45dc6f082ae51c807aacaae39c7d5d46292e4f1f7c428");
  CHECK(word_digest(first_moment.moment_scale()) ==
        "689b6d97289c973d1da4c57752748b216d108442d065fcae6a90ac70253df442");
  CHECK(code_digest(second_moment.moment_code()) ==
        "acabae5358b99e03ede913fa7967d32313ad53403f448e2c4f58f64ffaa98202");
  CHECK(word_digest(second_moment.moment_scale()) ==
        "f809feb34de6f9da1d1f52d9fe1ffb7032290a9d2677420e8763905ccfe948c4");
  const auto full_precision =
      canonical_fixture(true, configuration::OptimizerVariant::adamw32);
  const auto fp32_state = optimizer::create_state(full_precision, original);
  const auto fp32_first = device_step(
      full_precision, step_content(), original,
      canonical_gradients(original, -0.333F, first_pattern), fp32_state, none);
  CHECK(word_digest(fp32_first.parameter_registry()
                        .find(output_weight)
                        ->tensor()
                        .values()) ==
        word_digest(
            first.parameter_registry().find(output_weight)->tensor().values()));
}

void require_frozen_step_invariants(
    const configuration::ModelConfiguration &model,
    const engine::ParameterRegistry &before,
    const optimizer::OptimizerStepCandidate &first,
    const optimizer::OptimizerStepCandidate &second,
    const std::set<std::uint64_t> &frozen_set) {
  const auto &ages_first = first.optimizer_state().cohort_ages();
  const auto &ages_second = second.optimizer_state().cohort_ages();
  CHECK(ages_first.update_count() == 1U);
  CHECK(ages_second.update_count() == 2U);
  for (std::size_t cohort = 0U; cohort < ages_first.first_beta_product().size();
       ++cohort) {
    const bool was_frozen = frozen_set.contains(cohort);
    CHECK(
        std::bit_cast<std::uint32_t>(ages_first.first_beta_product()[cohort]) ==
        (was_frozen ? 0x3f80'0000U : 0x3f66'6666U));
    CHECK(std::bit_cast<std::uint32_t>(
              ages_first.second_beta_product()[cohort]) ==
          (was_frozen ? 0x3f80'0000U : 0x3f7f'be77U));
    CHECK(std::bit_cast<std::uint32_t>(
              ages_second.first_beta_product()[cohort]) ==
          (was_frozen ? 0x3f66'6666U : 0x3f4f'5c28U));
    CHECK(std::bit_cast<std::uint32_t>(
              ages_second.second_beta_product()[cohort]) ==
          (was_frozen ? 0x3f7f'be77U : 0x3f7f'7cffU));
  }
  const auto summary = verify_frozen_parameter_bits(
      model, before, first.parameter_registry(), frozen_set,
      "frozen cohort parameter changed during wide device step");
  CHECK(summary.frozen_elements > 0U);
  CHECK(summary.active_changed > 0U);
}

TEST_CASE("Should match canonical digests and preserve frozen cohorts when a "
          "wide graph state updates on the device") {
  // Given: both variants, graph gradients, a first step that freezes an input
  // cohort, a block normalization cohort and two intermediate cohorts (mixed
  // q8 blocks in the 65x64 rows and the 64x65 columns), and independent exact
  // digests from kamerton_canonical for every parameter and state byte plus
  // cpp_hip's deterministic transaction-generation identity across both steps.
  for (const auto &expected : wide_canonical_digests) {
    CAPTURE(configuration::identifier(expected.variant));
    const auto config = wide_fixture(expected.variant);
    auto owner = engine::initialize(config, support::initialization(23U));
    const auto state =
        optimizer::create_state(config, owner.parameter_registry());
    CHECK(owner.parameter_registry().fingerprint_sha256() ==
          expected.init_parameter_fp);
    CHECK(kamerton::cryptography::sha256_hex(optimizer::dump_state_tensorpack(
              config, owner.parameter_registry(), state)) ==
          expected.init_state_tp);
    const std::set<std::uint64_t> frozen_set{1U, 64U, 133U, 200U};
    const optimizer::OptimizerFreezeSelection frozen({1U, 64U, 133U, 200U});
    const optimizer::OptimizerFreezeSelection none({});
    const auto gradients = graph_gradients(owner);
    // When: two device steps run twice independently from the same inputs.
    const auto device_first =
        device_step(config, step_content(true), owner.parameter_registry(),
                    gradients, state, frozen);
    const auto device_first_repeat =
        device_step(config, step_content(true), owner.parameter_registry(),
                    gradients, state, frozen);
    const auto second_gradients =
        rebound(gradients, device_first.parameter_registry());
    const auto device_second =
        device_step(config, step_content(), device_first.parameter_registry(),
                    second_gradients, device_first.optimizer_state(), none);
    const auto device_second_repeat =
        device_step(config, step_content(), device_first.parameter_registry(),
                    second_gradients, device_first.optimizer_state(), none);
    // Then: every parameter, moment, q8 code/scale, and cohort age byte
    // matches kamerton_canonical on both steps, transaction generation matches
    // cpp_hip's deterministic law, frozen cohorts preserve exact parameter
    // bits and age 1.0F on step 1, and both steps repeat bitwise.
    require_same_candidate(config, device_first, device_first_repeat);
    require_same_candidate(config, device_second, device_second_repeat);
    require_canonical_candidate(config, device_first, expected.step1);
    require_canonical_candidate(config, device_second, expected.step2);
    require_frozen_step_invariants(config.model_configuration(),
                                   owner.parameter_registry(), device_first,
                                   device_second, frozen_set);
  }
}

TEST_CASE("Should age a reset cohort from one when its peers keep their "
          "products") {
  // Given: two applies (every cohort at age 2, update_count 2), then block 0
  // intermediate cohort 3 reset to its fresh age.
  const auto config = wide_fixture(configuration::OptimizerVariant::adamw32);
  auto owner = engine::initialize(config, support::initialization(29U));
  const auto gradients = graph_gradients(owner);
  const optimizer::OptimizerFreezeSelection none({});
  const auto once = device_step(
      config, step_content(), owner.parameter_registry(), gradients,
      optimizer::create_state(config, owner.parameter_registry()), none);
  const auto twice =
      device_step(config, step_content(), once.parameter_registry(),
                  rebound(gradients, once.parameter_registry()),
                  once.optimizer_state(), none);
  const auto cohort =
      block_zero_intermediate_cohort(config.model_configuration(), 3U);
  const auto reset = neuron_reset_state(config, twice.optimizer_state(), 3U);
  const auto third = rebound(gradients, twice.parameter_registry());
  // When: one more apply runs twice independently on the device.
  const auto device = device_step(
      config, step_content(), twice.parameter_registry(), third, reset, none);
  const auto repeat = device_step(
      config, step_content(), twice.parameter_registry(), third, reset, none);
  // Then: every parameter and state byte matches kamerton_canonical, the
  // transaction generation matches cpp_hip's deterministic law, and the reset
  // cohort is at age 1 (0.9, 0.999) while a peer is at age 3; update_count 3.
  CHECK(owner.parameter_registry().fingerprint_sha256() ==
        "51d2707d5e879ef8e978a0f3f445d6221d3b665e6583ce4d8b5e30e8624abfbd");
  CHECK(once.parameter_registry().fingerprint_sha256() ==
        "651a6f47e4009ef2f8ff3af08dc5140eb9c406946f638364629870724800163c");
  CHECK(twice.parameter_registry().fingerprint_sha256() ==
        "bd15a700de85a9add128f61bf635b6fb049808986d13c6be55c9bfbc139a9be1");
  CHECK(device.parameter_registry().fingerprint_sha256() ==
        "860f95a8a17739ac3c47360a23a28bdaecebbc0dd78c1f072ec94392993556d2");
  CHECK(kamerton::cryptography::sha256_hex(optimizer::dump_state_tensorpack(
            config, device.parameter_registry(), device.optimizer_state())) ==
        "bac9df1252ca575261a4ac742becd4f6801b383aa743b63b8a2b0ecb3cd04ca6");
  CHECK(device.parameter_registry().generation_identity().value() ==
        "ea3f686d536df88be0a473fe7281269e71be8ff485256c0b2545cb499db8f2c3");
  const auto &ages = device.optimizer_state().cohort_ages();
  CHECK(ages.update_count() == 3U);
  CHECK(std::bit_cast<std::uint32_t>(ages.first_beta_product()[cohort]) ==
        0x3f66'6666U);
  CHECK(std::bit_cast<std::uint32_t>(ages.second_beta_product()[cohort]) ==
        0x3f7f'be77U);
  CHECK(std::bit_cast<std::uint32_t>(ages.first_beta_product()[cohort - 1U]) ==
        0x3f3a'9fbdU);
  CHECK(std::bit_cast<std::uint32_t>(ages.second_beta_product()[cohort - 1U]) ==
        0x3f7f'3b98U);
  require_same_candidate(config, device, repeat);
}

TEST_CASE(
    "Should materialize fresh OPT-STATE-001 bytes when the device creates "
    "state from uniform fills") {
  for (const auto variant :
       {configuration::OptimizerVariant::adamw32,
        configuration::OptimizerVariant::hybrid_blockwise_adamw8bit}) {
    CAPTURE(configuration::identifier(variant));
    // Given: a wide configuration and its host fresh state.
    const auto config = wide_fixture(variant);
    const auto owner = engine::initialize(config, support::initialization(31U));
    const auto host =
        optimizer::create_state(config, owner.parameter_registry());
    // When: the device materializes fresh state without any host payload, and
    // an all-frozen apply then publishes it with only update_count advanced.
    auto &device = optimizer_port();
    const auto admissions_before = device.transfer_ledger().byte_count.at(
        static_cast<std::size_t>(kamerton::hip::backend::DeviceTransferKind::
                                     state_admission_upload));
    const auto fresh = optimizer::create_state_on_device(config, device);
    const auto admitted_moments =
        device.transfer_ledger().byte_count.at(static_cast<std::size_t>(
            kamerton::hip::backend::DeviceTransferKind::
                state_admission_upload)) -
        admissions_before;
    std::vector<std::uint64_t> every_cohort(
        optimizer::update_cohort_count(config.model_configuration()));
    for (std::size_t index = 0U; index < every_cohort.size(); ++index) {
      every_cohort[index] = index;
    }
    const optimizer::OptimizerFreezeSelection all(std::move(every_cohort));
    const engine::GradientRegistry gradients =
        canonical_gradients(owner.parameter_registry(), 0.0F, first_pattern);
    const auto frozen = optimizer::admit_freeze_selection_on_device(
        config.model_configuration(), all, device);
    const auto candidate = optimizer::apply_step_on_device(
        config, uploaded_views(owner.parameter_registry(), gradients), fresh,
        frozen, device);
    const auto published = optimizer::publish_device_step(
        config, step_content(true), owner.parameter_registry(), host, all,
        candidate, device);
    // Then: only the codebooks were uploaded for state, and the published
    // all-frozen state preserves every parameter bit, cohort age, and fresh
    // moment storage while advancing update_count and transaction generation.
    CHECK(admitted_moments ==
          (variant == configuration::OptimizerVariant::adamw32 ? 0U : 2048U));
    CHECK(registry_words(published.parameter_registry()) ==
          registry_words(owner.parameter_registry()));
    CHECK(published.parameter_registry().generation_identity() !=
          owner.parameter_registry().generation_identity());
    CHECK(published.optimizer_state().cohort_ages().update_count() == 1U);
    CHECK(std::ranges::equal(
        published.optimizer_state().cohort_ages().first_beta_product(),
        host.cohort_ages().first_beta_product()));
    CHECK(std::ranges::equal(
        published.optimizer_state().cohort_ages().second_beta_product(),
        host.cohort_ages().second_beta_product()));
    const auto published_bytes = optimizer::dump_state_tensorpack(
        config, published.parameter_registry(), published.optimizer_state());
    const auto host_bytes = optimizer::dump_state_tensorpack(
        config, owner.parameter_registry(), host);
    const kamerton::tensorpack::ResourceBudget pack_budget{
        .maximum_file_bytes = 64U * 1024U * 1024U,
        .maximum_tensor_count = 4096U,
        .maximum_total_payload_bytes = 64U * 1024U * 1024U,
    };
    const auto published_pack = kamerton::tensorpack::read_tensor_pack(
        published_bytes,
        kamerton::tensorpack::hash_tensor_pack(published_bytes), pack_budget);
    const auto host_pack = kamerton::tensorpack::read_tensor_pack(
        host_bytes, kamerton::tensorpack::hash_tensor_pack(host_bytes),
        pack_budget);
    REQUIRE(published_pack.records().size() == host_pack.records().size());
    bool saw_update_count = false;
    for (std::size_t index = 0U; index < published_pack.records().size();
         ++index) {
      const auto &published_rec = published_pack.records()[index];
      const auto &host_rec = host_pack.records()[index];
      CAPTURE(published_rec.name());
      if (published_rec.name() == "optimizer_state.update_count") {
        saw_update_count = true;
        CHECK(host_rec.name() == "optimizer_state.update_count");
        CHECK(std::ranges::equal(
            published_rec.payload(),
            kamerton::tensorpack::serialization::encode_little_endian_u64(1U)));
        CHECK(std::ranges::equal(
            host_rec.payload(),
            kamerton::tensorpack::serialization::encode_little_endian_u64(0U)));
      } else {
        CHECK(published_rec == host_rec);
      }
    }
    CHECK(saw_update_count);
  }
}

TEST_CASE("Should refuse before any program runs when the device apply is "
          "unlawful") {
  // Given: a canonical state and its uploaded views.
  const auto config =
      canonical_fixture(false, configuration::OptimizerVariant::adamw32);
  const auto initialized =
      engine::initialize(config, support::initialization(19U));
  const auto original =
      canonical_parameters(initialized.parameter_registry(), true);
  const auto state = optimizer::create_state(config, original);
  auto &device = optimizer_port();
  const optimizer::OptimizerFreezeSelection none({});
  const auto resident =
      optimizer::admit_state_on_device(config, original, state, device);
  const auto frozen = optimizer::admit_freeze_selection_on_device(
      config.model_configuration(), none, device);
  const auto views = uploaded_views(
      original, canonical_gradients(original, 0.5F, first_pattern));
  const auto programs_before = device.program_executions();
  // When: max exercises the stated case inputs.
  auto exhausted = resident;
  exhausted.update_count = std::numeric_limits<std::uint64_t>::max();
  // Then: update_count at its maximum refuses atomically.
  route_support::require_optimizer_error(
      [&] {
        static_cast<void>(optimizer::apply_step_on_device(
            config, views, exhausted, frozen, device));
      },
      optimizer::OptimizerErrorCode::update_count_overflow);
  // A missing gradient view refuses the inventory.
  auto partial = views;
  partial.gradients.pop_back();
  route_support::require_optimizer_error(
      [&] {
        static_cast<void>(optimizer::apply_step_on_device(
            config, partial, resident, frozen, device));
      },
      optimizer::OptimizerErrorCode::inventory_mismatch);
  // A freeze ordinal outside the plan refuses before any upload.
  const optimizer::OptimizerFreezeSelection outside(
      {optimizer::update_cohort_count(config.model_configuration())});
  route_support::require_optimizer_error(
      [&] {
        static_cast<void>(optimizer::admit_freeze_selection_on_device(
            config.model_configuration(), outside, device));
      },
      optimizer::OptimizerErrorCode::invalid_freeze_selection);
  CHECK(device.program_executions() == programs_before);
  // A nonfinite gradient is detected on the device and publishes nothing.
  auto nonfinite = views;
  std::vector<float> poisoned(
      original.entries().back().tensor().values().begin(),
      original.entries().back().tensor().values().end());
  poisoned.front() = std::numeric_limits<float>::quiet_NaN();
  nonfinite.gradients.back() = upload(poisoned);
  route_support::require_optimizer_error(
      [&] {
        static_cast<void>(optimizer::apply_step_on_device(
            config, nonfinite, resident, frozen, device));
      },
      optimizer::OptimizerErrorCode::nonfinite_value);
  // A view from another device port is rejected by the adapter.
  kamerton::hip::backend::HipDeviceExecutor other;
  auto foreign = views;
  const std::array<float, 1U> one{1.0F};
  foreign.parameters.front() =
      other.optimizer_device_port().upload_authenticated_state_view(
          binary32(1U), std::as_bytes(std::span(one)));
  CHECK_THROWS_AS(static_cast<void>(optimizer::apply_step_on_device(
                      config, foreign, resident, frozen, device)),
                  port::DevicePortError);
}

} // namespace
