#include "device_step.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "../optimizer_internal.hpp"
#include "device_step_internal.hpp"

namespace kamerton::hip::optimizer {

namespace {

/** contract: OPT-AGE-001 fresh product +1.0 as binary32 bits. */
constexpr std::uint32_t fresh_product_bits = 0x3f80'0000U;

[[nodiscard]] std::vector<ParameterPlan>
update_plan(const configuration::AdmittedConfiguration &configuration) {
  const auto &model = configuration.model_configuration();
  const auto &optimizer = detail::require_optimizer(configuration);
  std::vector<ParameterPlan> plan;
  for (const configuration::ParameterShapeDescriptor descriptor :
       configuration::plan_parameter_shapes(model)) {
    plan.push_back({
        .element_count = descriptor.shape().checked_element_count(),
        .q8 = detail::q8_eligible(optimizer.optimizer_variant(), descriptor),
        .decays = descriptor.kind() != configuration::ParameterKind::bias,
        .cohort_layout = detail::cohort_layout(model, descriptor),
    });
  }
  return plan;
}

} // namespace

namespace {

/** Authenticated OPT-STATE-001 codebooks, uploaded only for hybrid state. */
[[nodiscard]] std::optional<DeviceQ8Codebooks>
device_codebooks(configuration::OptimizerVariant variant,
                 port::OptimizerDevicePort &port) {
  if (variant != configuration::OptimizerVariant::hybrid_blockwise_adamw8bit) {
    return std::nullopt;
  }
  detail::authenticate_q8_codebooks();
  return DeviceQ8Codebooks{
      .signed_first_moment = upload_binary32(
          port, detail::q8_codebook(OptimizerMomentKind::first)),
      .unsigned_second_moment = upload_binary32(
          port, detail::q8_codebook(OptimizerMomentKind::second)),
  };
}

void require_clean_status(std::uint32_t status) {
  if ((status & port::cohort_address_status) != 0U) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "device cohort address left the update plan");
  }
  if ((status & port::gradient_nonfinite_status) != 0U) {
    throw OptimizerError(OptimizerErrorCode::nonfinite_value,
                         "optimizer gradient is nonfinite");
  }
  if (status != 0U) {
    throw OptimizerError(OptimizerErrorCode::nonfinite_value,
                         "device optimizer arithmetic is nonfinite");
  }
}

/** Refusal classes of a completed program's finite status. */
void require_clean(const port::ProgramReceipt &receipt) {
  require_clean_status(receipt.status);
}

class StatusBatchScope final {
public:
  explicit StatusBatchScope(port::OptimizerDevicePort &port) : port_(port) {
    port_.begin_status_batch();
  }
  ~StatusBatchScope() {
    if (active_) {
      port_.abort_status_batch();
    }
  }
  std::uint32_t finish() {
    active_ = false;
    return port_.finish_status_batch();
  }
  StatusBatchScope(const StatusBatchScope &) = delete;
  StatusBatchScope &operator=(const StatusBatchScope &) = delete;
  StatusBatchScope(StatusBatchScope &&) = delete;
  StatusBatchScope &operator=(StatusBatchScope &&) = delete;

private:
  port::OptimizerDevicePort &port_;
  bool active_ = true;
};

[[nodiscard]] port::ProgramScalars
program_scalars(const configuration::OptimizerConfiguration &optimizer,
                const ParameterPlan &plan) {
  return {
      .learning_rate = optimizer.learning_rate(),
      .beta_one = optimizer.beta_one(),
      .beta_two = optimizer.beta_two(),
      .optimizer_epsilon = optimizer.optimizer_epsilon(),
      .weight_decay = optimizer.weight_decay(),
      .decays = plan.decays,
      .cohort_layout = plan.cohort_layout,
  };
}

struct AdvancedProducts final {
  port::DeviceView first;
  port::DeviceView second;
};

[[nodiscard]] AdvancedProducts
advance_products(const configuration::OptimizerConfiguration &optimizer,
                 const DeviceOptimizerState &state,
                 const port::DeviceView &frozen_cohorts,
                 port::OptimizerDevicePort &port) {
  const std::uint64_t cohorts = frozen_cohorts.shape().element_count;
  auto receipt = port.execute_optimizer_program({
      .program = port::ProgramIdentity::advance_cohort_products,
      .inputs =
          {
              state.first_beta_product,
              state.second_beta_product,
              frozen_cohorts,
          },
      .scalars =
          {
              .learning_rate = 0.0F,
              .beta_one = optimizer.beta_one(),
              .beta_two = optimizer.beta_two(),
              .optimizer_epsilon = 0.0F,
              .weight_decay = 0.0F,
              .decays = false,
              .cohort_layout =
                  {
                      .base = 0U,
                      .divisor = 1U,
                      .kind = port::CohortIndexKind::flat,
                  },
          },
      .outputs = {binary32_shape(cohorts), binary32_shape(cohorts)},
  });
  require_clean(receipt);
  return {
      .first = std::move(receipt.outputs[0U]),
      .second = std::move(receipt.outputs[1U]),
  };
}

[[nodiscard]] port::ProgramReceipt update_binary32(
    const port::DeviceView &parameter, const port::DeviceView &gradient,
    const DeviceBinary32Moments &moments, const AdvancedProducts &products,
    const port::DeviceView &frozen_cohorts,
    const configuration::OptimizerConfiguration &optimizer,
    const ParameterPlan &plan, port::OptimizerDevicePort &port) {
  const auto shape = binary32_shape(plan.element_count);
  return port.execute_optimizer_program({
      .program = port::ProgramIdentity::update_binary32_moment_parameter,
      .inputs =
          {
              parameter,
              gradient,
              moments.first_moment,
              moments.second_moment,
              products.first,
              products.second,
              frozen_cohorts,
          },
      .scalars = program_scalars(optimizer, plan),
      .outputs = {shape, shape, shape},
  });
}

[[nodiscard]] port::ProgramReceipt
update_q8(const port::DeviceView &parameter, const port::DeviceView &gradient,
          const DeviceQ8Moments &moments, const AdvancedProducts &products,
          const port::DeviceView &frozen_cohorts,
          const DeviceQ8Codebooks &codebooks,
          const configuration::OptimizerConfiguration &optimizer,
          const ParameterPlan &plan, port::OptimizerDevicePort &port) {
  const auto codes = unsigned8_shape(plan.element_count);
  const auto scales =
      binary32_shape(detail::q8_block_count(plan.element_count));
  return port.execute_optimizer_program({
      .program = port::ProgramIdentity::update_hybrid_q8_parameter,
      .inputs =
          {
              parameter,
              gradient,
              moments.first_moment_code,
              moments.first_moment_scale,
              moments.second_moment_code,
              moments.second_moment_scale,
              products.first,
              products.second,
              frozen_cohorts,
              codebooks.signed_first_moment,
              codebooks.unsigned_second_moment,
          },
      .scalars = program_scalars(optimizer, plan),
      .outputs =
          {
              binary32_shape(plan.element_count),
              codes,
              scales,
              codes,
              scales,
          },
  });
}

void require_inventory(const std::vector<ParameterPlan> &plan,
                       const DeviceParameterGradientViews &views,
                       const DeviceOptimizerState &state,
                       const port::DeviceView &frozen_cohorts,
                       std::uint64_t cohort_count) {
  if (views.parameters.size() != plan.size() ||
      views.gradients.size() != plan.size() ||
      state.moments.size() != plan.size()) {
    throw OptimizerError(OptimizerErrorCode::inventory_mismatch,
                         "device optimizer inventory differs from GRAPH-001");
  }
  for (std::size_t index = 0U; index < plan.size(); ++index) {
    const auto shape = binary32_shape(plan[index].element_count);
    require_view(views.parameters[index], shape, "parameter");
    require_view(views.gradients[index], shape, "gradient");
    require_moments(state.moments[index], plan[index]);
  }
  require_view(frozen_cohorts, unsigned8_shape(cohort_count), "freeze mask");
  require_view(state.first_beta_product, binary32_shape(cohort_count),
               "first_beta_product");
  require_view(state.second_beta_product, binary32_shape(cohort_count),
               "second_beta_product");
}

} // namespace

DeviceOptimizerState
admit_state_on_device(const configuration::AdmittedConfiguration &configuration,
                      const engine::ParameterRegistry &parameters,
                      const OptimizerState &state,
                      device_port::OptimizerDevicePort &port) {
  const auto &optimizer = detail::require_optimizer(configuration);
  detail::validate_compatibility(configuration, state);
  static_cast<void>(detail::validate_state(configuration.model_configuration(),
                                           optimizer, parameters, state));
  std::vector<DeviceMomentViews> moments;
  moments.reserve(state.parameter_states().size());
  for (const auto &parameter_state : state.parameter_states()) {
    moments.push_back(upload_moments(port, parameter_state));
  }
  return {
      .optimizer_variant = state.optimizer_variant(),
      .moments = std::move(moments),
      .first_beta_product =
          upload_binary32(port, state.cohort_ages().first_beta_product()),
      .second_beta_product =
          upload_binary32(port, state.cohort_ages().second_beta_product()),
      .codebooks = device_codebooks(state.optimizer_variant(), port),
      .update_count = state.cohort_ages().update_count(),
  };
}

DeviceOptimizerState create_state_on_device(
    const configuration::AdmittedConfiguration &configuration,
    device_port::OptimizerDevicePort &port) {
  const auto &optimizer = detail::require_optimizer(configuration);
  const auto cohorts = static_cast<std::uint64_t>(
      detail::cohort_count(configuration.model_configuration()));
  std::vector<DeviceMomentViews> moments;
  for (const auto &plan : update_plan(configuration)) {
    moments.push_back(fresh_moments(port, plan));
  }
  return {
      .optimizer_variant = optimizer.optimizer_variant(),
      .moments = std::move(moments),
      .first_beta_product = port.materialize_fresh_uniform_view(
          binary32_shape(cohorts), fresh_product_bits),
      .second_beta_product = port.materialize_fresh_uniform_view(
          binary32_shape(cohorts), fresh_product_bits),
      .codebooks = device_codebooks(optimizer.optimizer_variant(), port),
      .update_count = 0U,
  };
}

device_port::DeviceView admit_freeze_selection_on_device(
    const configuration::ModelConfiguration &model_configuration,
    const OptimizerFreezeSelection &selection,
    device_port::OptimizerDevicePort &port) {
  return upload_unsigned8(
      port, detail::frozen_cohort_mask(
                detail::cohort_count(model_configuration), selection));
}

DeviceOptimizerStepCandidate
apply_step_on_device(const configuration::AdmittedConfiguration &configuration,
                     const DeviceParameterGradientViews &views,
                     const DeviceOptimizerState &state,
                     const device_port::DeviceView &frozen_cohorts,
                     device_port::OptimizerDevicePort &port) {
  const auto &optimizer = detail::require_optimizer(configuration);
  detail::require_incrementable_update_count(state.update_count);
  if (state.optimizer_variant != optimizer.optimizer_variant()) {
    throw OptimizerError(OptimizerErrorCode::invalid_state,
                         "device optimizer variant differs from configuration");
  }
  const auto plan = update_plan(configuration);
  require_inventory(plan, views, state, frozen_cohorts,
                    static_cast<std::uint64_t>(detail::cohort_count(
                        configuration.model_configuration())));
  StatusBatchScope batch_scope(port);
  const auto products =
      advance_products(optimizer, state, frozen_cohorts, port);
  std::vector<device_port::DeviceView> parameters;
  std::vector<DeviceMomentViews> moments;
  parameters.reserve(plan.size());
  moments.reserve(plan.size());
  for (std::size_t index = 0U; index < plan.size(); ++index) {
    if (plan[index].q8) {
      if (!state.codebooks.has_value()) {
        throw OptimizerError(OptimizerErrorCode::invalid_state,
                             "hybrid device state lacks its q8 codebooks");
      }
      const auto &q8_moments = std::get<DeviceQ8Moments>(state.moments[index]);
      auto receipt = update_q8(views.parameters[index], views.gradients[index],
                               q8_moments, products, frozen_cohorts,
                               *state.codebooks, optimizer, plan[index], port);
      require_clean(receipt);
      append_parameter_receipt(parameters, moments, std::move(receipt),
                               StepMomentLayout::q8);
    } else {
      const auto &fp32_moments =
          std::get<DeviceBinary32Moments>(state.moments[index]);
      auto receipt = update_binary32(
          views.parameters[index], views.gradients[index], fp32_moments,
          products, frozen_cohorts, optimizer, plan[index], port);
      require_clean(receipt);
      append_parameter_receipt(parameters, moments, std::move(receipt),
                               StepMomentLayout::binary32);
    }
  }
  const auto batch_status = batch_scope.finish();
  require_clean_status(batch_status);
  return {
      .parameters = std::move(parameters),
      .state =
          {
              .optimizer_variant = state.optimizer_variant,
              .moments = std::move(moments),
              .first_beta_product = products.first,
              .second_beta_product = products.second,
              .codebooks = state.codebooks,
              .update_count = state.update_count + 1U,
          },
  };
}

} // namespace kamerton::hip::optimizer
