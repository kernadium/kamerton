#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/configuration/parameter_shape_plan.hpp"

namespace kamerton::configuration {

/** Closed optimizer-state compatibility projection, independent of exact run
 * identity. */
class OptimizerStateCompatibility final {
public:
  static constexpr std::size_t maximum_byte_count = 707U;
  [[nodiscard]] const std::string &model_sha256() const noexcept {
    return model_sha256_;
  }
  [[nodiscard]] OptimizerVariant optimizer_variant() const noexcept {
    return optimizer_variant_;
  }
  [[nodiscard]] NumericDataType master_data_type() const noexcept {
    return master_data_type_;
  }
  [[nodiscard]] float beta_one() const noexcept { return beta_one_; }
  [[nodiscard]] float beta_two() const noexcept { return beta_two_; }
  [[nodiscard]] std::vector<std::byte> canonical_bytes() const;
  [[nodiscard]] std::string sha256() const;
  [[nodiscard]] std::optional<std::string_view>
  first_difference(const OptimizerStateCompatibility &other) const noexcept;

private:
  friend OptimizerStateCompatibility
  optimizer_state_compatibility(const AdmittedConfiguration &configuration);
  friend OptimizerStateCompatibility
  parse_optimizer_state_compatibility(std::span<const std::byte> bytes,
                                      std::string_view expected_sha256);
  OptimizerStateCompatibility(std::string model_sha256,
                              OptimizerVariant optimizer_variant,
                              float beta_one, NumericDataType master_data_type,
                              float beta_two);
  std::string model_sha256_;
  OptimizerVariant optimizer_variant_;
  NumericDataType master_data_type_;
  float beta_one_;
  float beta_two_;
};

[[nodiscard]] OptimizerStateCompatibility
optimizer_state_compatibility(const AdmittedConfiguration &configuration);
[[nodiscard]] OptimizerStateCompatibility
parse_optimizer_state_compatibility(std::span<const std::byte> bytes,
                                    std::string_view expected_sha256);

template <typename ErrorType, auto InvalidCode>
class BasicFreezeSelection final {
public:
  explicit BasicFreezeSelection(
      std::vector<std::uint64_t> update_cohort_ordinals)
      : update_cohort_ordinals_(std::move(update_cohort_ordinals)) {
    if (!std::ranges::is_sorted(update_cohort_ordinals_) ||
        std::ranges::adjacent_find(update_cohort_ordinals_) !=
            update_cohort_ordinals_.end()) {
      throw ErrorType(InvalidCode,
                      "freeze cohorts must be strictly increasing");
    }
  }

  [[nodiscard]] std::span<const std::uint64_t>
  update_cohort_ordinals() const & noexcept {
    return update_cohort_ordinals_;
  }
  [[nodiscard]] std::span<const std::uint64_t>
  update_cohort_ordinals() const && = delete;

private:
  std::vector<std::uint64_t> update_cohort_ordinals_;
};

template <typename ParameterRegistry, typename OptimizerState>
class BasicOptimizerStepCandidateBase : public MoveOnlyOwnerBase {
public:
  [[nodiscard]] const ParameterRegistry &parameter_registry() const & noexcept {
    return parameter_registry_;
  }
  [[nodiscard]] const ParameterRegistry &parameter_registry() const && = delete;
  [[nodiscard]] const OptimizerState &optimizer_state() const & noexcept {
    return optimizer_state_;
  }
  [[nodiscard]] const OptimizerState &optimizer_state() const && = delete;

protected:
  BasicOptimizerStepCandidateBase(ParameterRegistry parameter_registry,
                                  OptimizerState optimizer_state)
      : parameter_registry_(std::move(parameter_registry)),
        optimizer_state_(std::move(optimizer_state)) {}

  [[nodiscard]] ParameterRegistry take_parameter_registry() && noexcept {
    return std::move(parameter_registry_);
  }
  [[nodiscard]] OptimizerState take_optimizer_state() && noexcept {
    return std::move(optimizer_state_);
  }

private:
  ParameterRegistry parameter_registry_;
  OptimizerState optimizer_state_;
};

} // namespace kamerton::configuration
