#include "doctest/doctest.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "optimizer_state_test_support.hpp"

// The optimizer-state validators every optimizer operation runs first:
// validate_state (inventory, generation, moment storage, cohort products),
// validate_registry, validate_compatibility and require_optimizer, each
// defect reached on an otherwise exact fresh state with its exact code and
// message.

using namespace kamerton::hip::optimizer::optimizer_state_test_support;

namespace {
using Access = optimizer::detail::OptimizerStateAccess;
using optimizer::OptimizerErrorCode;

/** The optimizer configuration fixture with one replacement in its JSON. */
[[nodiscard]] configuration::AdmittedConfiguration
configuration_with(bool include_output_bias,
                   std::string_view optimizer_before = {},
                   std::string_view optimizer_after = {}) {
  std::string payload = fp32_optimizer_payload(
      include_output_bias, 1U,
      optimizer_before.empty()
          ? std::nullopt
          : std::optional(configuration::OptimizerVariant::adamw32));
  if (!optimizer_before.empty()) {
    support::replace_once(payload, std::string(optimizer_before),
                          std::string(optimizer_after));
  }
  return support::admit_payload(payload);
}

/** Every part of an optimizer state, editable before it is rebuilt. */
struct Parts final {
  configuration::OptimizerVariant variant;
  std::vector<optimizer::OptimizerParameterState> parameters;
  std::vector<float> first_products;
  std::vector<float> second_products;
  std::uint64_t update_count;
  std::string generation;
  std::string configuration_sha256;
};

[[nodiscard]] Parts parts_of(const optimizer::OptimizerState &state) {
  const auto &ages = state.cohort_ages();
  return {.variant = state.optimizer_variant(),
          .parameters = {state.parameter_states().begin(),
                         state.parameter_states().end()},
          .first_products = {ages.first_beta_product().begin(),
                             ages.first_beta_product().end()},
          .second_products = {ages.second_beta_product().begin(),
                              ages.second_beta_product().end()},
          .update_count = ages.update_count(),
          .generation = state.parameter_generation_identity().value(),
          .configuration_sha256 = state.configuration_sha256()};
}

[[nodiscard]] optimizer::OptimizerState
state_of(Parts parts,
         const configuration::OptimizerStateCompatibility &compatibility) {
  return Access::state(
      parts.variant, std::move(parts.parameters),
      Access::ages(std::move(parts.first_products),
                   std::move(parts.second_products), parts.update_count),
      engine::ParameterGenerationIdentity(std::move(parts.generation)),
      std::move(parts.configuration_sha256), compatibility);
}

[[nodiscard]] optimizer::OptimizerState
edited(const optimizer::OptimizerState &state,
       const std::function<void(Parts &)> &edit) {
  auto parts = parts_of(state);
  edit(parts);
  return state_of(std::move(parts), state.compatibility());
}

/** The exact outcome of an operation: "admitted", the message of the
 * expected code, or "another refusal code". */
[[nodiscard]] std::string outcome(const std::function<void()> &operation,
                                  OptimizerErrorCode code) {
  try {
    operation();
  } catch (const optimizer::OptimizerError &error) {
    return error.code() == code ? error.what() : "another refusal code";
  }
  return "admitted";
}

struct StateCase final {
  std::string_view case_id;
  std::function<void(Parts &)> edit;
  OptimizerErrorCode code;
  std::string_view message;
};

[[nodiscard]] optimizer::OptimizerParameterState
with_moments(const optimizer::OptimizerParameterState &parameter,
             optimizer::OptimizerMomentStorage first,
             optimizer::OptimizerMomentStorage second) {
  return Access::parameter(parameter.canonical_name(), std::move(first),
                           std::move(second));
}

[[nodiscard]] dtypes::OwnedTensor<float>
filled(const configuration::TensorShape &shape, float value) {
  return {std::vector<float>(
              static_cast<std::size_t>(shape.checked_element_count()), value),
          shape};
}

TEST_CASE("Should refuse an AdamW32 state whose inventory, generation, moments "
          "or cohort products differ from its parameters when given the exact "
          "fresh AdamW32 state of one initialized generation") {
  // Given: the exact fresh AdamW32 state of one initialized generation.
  const auto configuration = training_configuration();
  const auto initialized =
      engine::initialize(configuration, support::initialization(11U));
  const auto &registry = initialized.parameter_registry();
  const auto fresh = optimizer::create_state(configuration, registry);
  const auto shape = registry.entries().front().tensor().shape();
  const auto wider = ::kamerton::configuration::TensorShape(
      std::array<std::uint64_t, 1U>{shape.checked_element_count() + 1U});
  const auto first_moment = [](std::function<optimizer::OptimizerMomentStorage(
                                   const configuration::TensorShape &)>
                                   moment) {
    return [moment = std::move(moment)](Parts &parts) {
      auto &parameter = parts.parameters.front();
      const auto &tensor =
          std::get<dtypes::OwnedTensor<float>>(parameter.second_moment());
      parameter = with_moments(parameter, moment(tensor.shape()),
                               parameter.second_moment());
    };
  };
  const auto product = [](bool first, std::size_t index, float value) {
    return [first, index, value](Parts &parts) {
      (first ? parts.first_products : parts.second_products).at(index) = value;
    };
  };
  const std::string outside = "cohort product is outside canonical [0,1]";
  const std::string count = "cohort product count differs from OPT-AGE-001";
  const std::array<StateCase, 16U> cases{{
      {.case_id = "fresh",
       .edit = [](Parts &) {},
       .code = OptimizerErrorCode::invalid_state,
       .message = "admitted"},
      {.case_id = "another_generation",
       .edit = [](Parts &parts) { parts.generation = std::string(64U, 'd'); },
       .code = OptimizerErrorCode::parameter_generation_mismatch,
       .message = "optimizer state belongs to another parameter generation"},
      {.case_id = "parameter_state_missing",
       .edit = [](Parts &parts) { parts.parameters.pop_back(); },
       .code = OptimizerErrorCode::inventory_mismatch,
       .message = "optimizer parameter-state count changed"},
      {.case_id = "parameter_states_reordered",
       .edit =
           [](Parts &parts) {
             std::swap(parts.parameters.at(0U), parts.parameters.at(1U));
           },
       .code = OptimizerErrorCode::inventory_mismatch,
       .message = "optimizer parameter-state order changed"},
      {.case_id = "fp32_moment_shape",
       .edit = first_moment([&wider](const configuration::TensorShape &) {
         return filled(wider, 0.0F);
       }),
       .code = OptimizerErrorCode::invalid_state,
       .message = "fp32 moment shape differs from its parameter"},
      {.case_id = "fp32_moment_nonfinite",
       .edit = first_moment([](const configuration::TensorShape &moment) {
         return filled(moment, std::numeric_limits<float>::quiet_NaN());
       }),
       .code = OptimizerErrorCode::nonfinite_value,
       .message = "fp32 optimizer moment is nonfinite"},
      {.case_id = "fp32_moment_negative_first",
       .edit = first_moment([](const configuration::TensorShape &moment) {
         return filled(moment, -0.5F);
       }),
       .code = OptimizerErrorCode::invalid_state,
       .message = "admitted"},
      {.case_id = "second_moment_negative",
       .edit =
           [](Parts &parts) {
             auto &parameter = parts.parameters.front();
             const auto &tensor = std::get<dtypes::OwnedTensor<float>>(
                 parameter.second_moment());
             parameter = with_moments(parameter, parameter.first_moment(),
                                      filled(tensor.shape(), -0.5F));
           },
       .code = OptimizerErrorCode::invalid_state,
       .message = "second_moment contains a negative value"},
      {.case_id = "q8_moment_not_eligible",
       .edit = first_moment([](const configuration::TensorShape &moment) {
         return Access::q8(
             std::vector<std::uint8_t>(
                 static_cast<std::size_t>(moment.checked_element_count()),
                 127U),
             {0.0F}, moment);
       }),
       .code = OptimizerErrorCode::invalid_state,
       .message = "ineligible optimizer moment is not fp32"},
      {.case_id = "first_product_count",
       .edit = [](Parts &parts) { parts.first_products.pop_back(); },
       .code = OptimizerErrorCode::invalid_state,
       .message = count},
      {.case_id = "second_product_count",
       .edit = [](Parts &parts) { parts.second_products.push_back(1.0F); },
       .code = OptimizerErrorCode::invalid_state,
       .message = count},
      {.case_id = "first_product_above_one",
       .edit = product(true, 0U, 1.5F),
       .code = OptimizerErrorCode::invalid_state,
       .message = outside},
      {.case_id = "first_product_negative",
       .edit = product(true, 1U, -0.25F),
       .code = OptimizerErrorCode::invalid_state,
       .message = outside},
      {.case_id = "first_product_negative_zero",
       .edit = product(true, 2U, -0.0F),
       .code = OptimizerErrorCode::invalid_state,
       .message = outside},
      {.case_id = "second_product_nonfinite",
       .edit = product(false, 0U, std::numeric_limits<float>::infinity()),
       .code = OptimizerErrorCode::nonfinite_value,
       .message = "second_beta_product is nonfinite"},
      {.case_id = "products_zero_and_half",
       .edit =
           [](Parts &parts) {
             parts.first_products.front() = 0.0F;
             parts.second_products.back() = 0.5F;
           },
       .code = OptimizerErrorCode::invalid_state,
       .message = "admitted"},
  }};
  // When: state validation consumes each altered inventory or moment payload.
  for (const auto &row : cases) {
    CAPTURE(row.case_id);
    const auto state = edited(fresh, row.edit);
    const auto refusal = outcome(
        [&] {
          static_cast<void>(optimizer::detail::validate_state(
              configuration.model_configuration(),
              *configuration.optimizer_configuration(), registry, state));
        },
        row.code);
    CAPTURE(refusal);
    support::expect(refusal == row.message, "optimizer state refusal differs");
  }
  // And: the same state is refused under a hybrid optimizer configuration.
  const auto hybrid = training_configuration(
      configuration::OptimizerVariant::hybrid_blockwise_adamw8bit);
  // Then: validate_state admits the fresh and lawful states and refuses
  // every defect with its exact code and message.
  CHECK(outcome(
            [&] {
              static_cast<void>(optimizer::detail::validate_state(
                  hybrid.model_configuration(),
                  *hybrid.optimizer_configuration(), registry, fresh));
            },
            OptimizerErrorCode::invalid_state) ==
        "optimizer variant differs from configuration");
}

TEST_CASE("Should refuse a hybrid 8-bit state whose eligible moments are not "
          "q8 of the parameter shape when given the fresh hybrid state of the "
          "wide fixture, where every 64x64 matrix weight is q8-eligible") {
  // Given: the fresh hybrid state of the wide fixture, where every 64x64
  // matrix weight is q8-eligible.
  const auto configuration = training_configuration(
      configuration::OptimizerVariant::hybrid_blockwise_adamw8bit, true);
  const auto initialized =
      engine::initialize(configuration, support::initialization(13U));
  const auto &registry = initialized.parameter_registry();
  const auto fresh = optimizer::create_state(configuration, registry);
  std::size_t eligible = registry.entries().size();
  for (std::size_t index = 0U; index < registry.entries().size(); ++index) {
    if (optimizer::detail::q8_eligible(
            fresh.optimizer_variant(),
            registry.entries()[index].descriptor())) {
      eligible = index;
      break;
    }
  }
  REQUIRE(eligible < registry.entries().size());
  const auto shape = registry.entries()[eligible].tensor().shape();
  const auto q8 = std::get<optimizer::Q8MomentStorage>(
      fresh.parameter_states()[eligible].first_moment());
  const std::array<
      std::pair<std::string_view, optimizer::OptimizerMomentStorage>, 3U>
      moments{{
          {"admitted", q8},
          {"eligible hybrid moment is not q8", filled(shape, 0.0F)},
          {"q8 moment shape differs from its parameter",
           Access::q8({q8.moment_code().begin(), q8.moment_code().end()},
                      {q8.moment_scale().begin(), q8.moment_scale().end()},
                      ::kamerton::configuration::TensorShape(
                          std::array<std::uint64_t, 1U>{
                              shape.checked_element_count()}))},
      }};
  // When: state validation compares each eligible moment with its parameter.
  // Then: only the q8 moment of the parameter's own shape is admitted.
  for (const auto &[message, moment] : moments) {
    CAPTURE(message);
    const auto state = edited(fresh, [&](Parts &parts) {
      auto &parameter = parts.parameters.at(eligible);
      parameter = with_moments(parameter, moment, parameter.second_moment());
    });
    const auto refusal = outcome(
        [&] {
          static_cast<void>(optimizer::detail::validate_state(
              configuration.model_configuration(),
              *configuration.optimizer_configuration(), registry, state));
        },
        OptimizerErrorCode::invalid_state);
    CAPTURE(refusal);
    support::expect(refusal == message, "hybrid moment refusal differs");
  }
}

TEST_CASE("Should refuse a parameter registry that differs from the GRAPH-001 "
          "plan in count or descriptor when given the registry of the tiny "
          "model with an output bias") {
  // Given: the registry of the tiny model with an output bias.
  const auto configuration = training_configuration();
  const auto initialized =
      engine::initialize(configuration, support::initialization(11U));
  const auto &registry = initialized.parameter_registry();
  const auto without_bias = configuration_with(false);
  const auto wide =
      training_configuration(configuration::OptimizerVariant::adamw32, true);
  // When: registry validation compares the parameters with each graph plan.
  // Then: the plan without the bias and the wide plan refuse it.
  CHECK(outcome(
            [&] {
              optimizer::detail::validate_registry(
                  without_bias.model_configuration(), registry);
            },
            OptimizerErrorCode::inventory_mismatch) ==
        "parameter count differs from GRAPH-001");
  CHECK(outcome(
            [&] {
              optimizer::detail::validate_registry(wide.model_configuration(),
                                                   registry);
            },
            OptimizerErrorCode::inventory_mismatch) ==
        "parameter descriptor differs from GRAPH-001");
}

TEST_CASE("Should refuse optimizer-state provenance or compatibility that "
          "differs from the live configuration when given the fresh AdamW32 "
          "state and configurations differing in one compatibility field, or "
          "selecting no optimizer") {
  // Given: the fresh AdamW32 state and configurations differing in one
  // compatibility field, or selecting no optimizer.
  const auto configuration = training_configuration();
  const auto initialized =
      engine::initialize(configuration, support::initialization(11U));
  const auto &registry = initialized.parameter_registry();
  const auto fresh = optimizer::create_state(configuration, registry);
  const auto hybrid = training_configuration(
      configuration::OptimizerVariant::hybrid_blockwise_adamw8bit);
  const auto hybrid_state = optimizer::create_state(hybrid, registry);
  const std::string provenance =
      "optimizer state provenance or variant changed";
  const auto uppercase = edited(fresh, [](Parts &parts) {
    parts.configuration_sha256 = std::string(64U, 'A');
  });
  const auto foreign_compatibility =
      state_of(parts_of(fresh), hybrid_state.compatibility());
  const std::array<std::pair<const configuration::AdmittedConfiguration *,
                             const optimizer::OptimizerState *>,
                   3U>
      provenance_cases{{{&configuration, &fresh},
                        {&configuration, &uppercase},
                        {&configuration, &foreign_compatibility}}};
  const std::array<std::string_view, 3U> provenance_outcomes{
      "admitted", provenance, provenance};
  for (std::size_t index = 0U; index < provenance_cases.size(); ++index) {
    CAPTURE(index);
    const auto &[live, state] = provenance_cases.at(index);
    CHECK(outcome(
              [&] { optimizer::detail::validate_compatibility(*live, *state); },
              OptimizerErrorCode::invalid_state) ==
          provenance_outcomes.at(index));
  }
  const auto beta_one = configuration_with(
      true, "\"beta_one\":0.8999999761581421", "\"beta_one\":0.5");
  const auto beta_two = configuration_with(
      true, "\"beta_two\":0.9990000128746033", "\"beta_two\":0.5");
  const auto wide =
      training_configuration(configuration::OptimizerVariant::adamw32, true);
  const std::array<
      std::pair<const configuration::AdmittedConfiguration *, std::string_view>,
      4U>
      differences{{{&hybrid, "optimizer_variant"},
                   {&beta_one, "beta_one"},
                   {&beta_two, "beta_two"},
                   {&wide, "model_sha256"}}};
  // When: compatibility validation compares each live configuration field.
  for (const auto &[live, field] : differences) {
    CAPTURE(field);
    // Then: each live configuration names its differing field.
    CHECK(outcome(
              [&] { optimizer::detail::validate_compatibility(*live, fresh); },
              OptimizerErrorCode::incompatible_configuration) ==
          "optimizer_state_compatibility." + std::string(field) + " differs");
  }
  // And: an optimizer operation requires an optimizer configuration.
  const auto graph_only = configuration_with(true);
  CHECK(outcome(
            [&] {
              static_cast<void>(
                  optimizer::detail::require_optimizer(graph_only));
            },
            OptimizerErrorCode::invalid_state) ==
        "optimizer operation requires optimizer_configuration");
}

} // namespace
