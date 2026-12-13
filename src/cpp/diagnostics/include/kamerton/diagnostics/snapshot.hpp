#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/diagnostics/error.hpp"

namespace kamerton::diagnostics {

enum class DiagnosticNeuronSignal : std::uint8_t {
  activation,
  gradient,
  gate_preactivation,
};

enum class DiagnosticLayerSignal : std::uint8_t {
  activation,
  activation_gradient,
};

/** Privately owned nonempty finite binary64 evidence. */
class DiagnosticNumericSeries final {
public:
  explicit DiagnosticNumericSeries(std::vector<double> values);

  [[nodiscard]] std::size_t size() const noexcept { return values_.size(); }
  [[nodiscard]] double at(std::size_t index) const;
  [[nodiscard]] const std::vector<double> &values() const & noexcept {
    return values_;
  }
  [[nodiscard]] const std::vector<double> &values() const && = delete;

  friend bool operator==(const DiagnosticNumericSeries &,
                         const DiagnosticNumericSeries &) = default;

private:
  std::vector<double> values_;
};

/** Privately owned finite row-major matrix evidence. */
class DiagnosticNumericMatrix final {
public:
  DiagnosticNumericMatrix(std::size_t row_count, std::size_t column_count,
                          std::vector<double> values);

  [[nodiscard]] std::size_t row_count() const noexcept { return row_count_; }
  [[nodiscard]] std::size_t column_count() const noexcept {
    return column_count_;
  }
  [[nodiscard]] const DiagnosticNumericSeries &values() const & noexcept {
    return values_;
  }
  [[nodiscard]] const DiagnosticNumericSeries &values() const && = delete;
  [[nodiscard]] double at(std::size_t row, std::size_t column) const;

  friend bool operator==(const DiagnosticNumericMatrix &,
                         const DiagnosticNumericMatrix &) = default;

private:
  std::size_t row_count_;
  std::size_t column_count_;
  DiagnosticNumericSeries values_;
};

/** Decoded logical moments and per-element bias-correction products. */
class DiagnosticOptimizerParameterSnapshot final {
public:
  DiagnosticOptimizerParameterSnapshot(
      DiagnosticNumericSeries first_moment,
      DiagnosticNumericSeries second_moment,
      DiagnosticNumericSeries first_beta_product,
      DiagnosticNumericSeries second_beta_product, bool uses_blockwise_q8);

  [[nodiscard]] const DiagnosticNumericSeries &first_moment() const noexcept {
    return first_moment_;
  }
  [[nodiscard]] const DiagnosticNumericSeries &second_moment() const noexcept {
    return second_moment_;
  }
  [[nodiscard]] const DiagnosticNumericSeries &
  first_beta_product() const noexcept {
    return first_beta_product_;
  }
  [[nodiscard]] const DiagnosticNumericSeries &
  second_beta_product() const noexcept {
    return second_beta_product_;
  }
  [[nodiscard]] bool uses_blockwise_q8() const noexcept {
    return uses_blockwise_q8_;
  }

private:
  DiagnosticNumericSeries first_moment_;
  DiagnosticNumericSeries second_moment_;
  DiagnosticNumericSeries first_beta_product_;
  DiagnosticNumericSeries second_beta_product_;
  bool uses_blockwise_q8_;
};

/** Consumer-owned read-only engine evidence port. */
class ReadOnlyDiagnosticEngineSnapshot : public DiagnosticPolymorphicPort {
public:
  [[nodiscard]] virtual std::string_view configuration_sha256() const = 0;
  [[nodiscard]] virtual std::string_view parameter_generation_id() const = 0;
  [[nodiscard]] virtual std::string_view snapshot_identity_sha256() const = 0;
  [[nodiscard]] virtual const DiagnosticNumericSeries *
  parameter_gradient(std::size_t parameter_index) const = 0;
  [[nodiscard]] virtual const DiagnosticNumericSeries *
  per_sample_losses() const = 0;
  [[nodiscard]] virtual const DiagnosticNumericMatrix *
  layer_signal(std::size_t layer_ordinal,
               DiagnosticLayerSignal signal) const = 0;
  [[nodiscard]] virtual const DiagnosticNumericMatrix *
  neuron_signal(std::size_t block_number,
                DiagnosticNeuronSignal signal) const = 0;
  [[nodiscard]] virtual const DiagnosticNumericSeries *
  parameter(std::size_t parameter_index) const = 0;
};

/** Consumer-owned read-only optimizer evidence port. */
class ReadOnlyDiagnosticOptimizerSnapshot : public DiagnosticPolymorphicPort {
public:
  [[nodiscard]] virtual std::string_view configuration_sha256() const = 0;
  [[nodiscard]] virtual std::string_view optimizer_variant_id() const = 0;
  [[nodiscard]] virtual std::string_view parameter_generation_id() const = 0;
  [[nodiscard]] virtual std::string_view snapshot_identity_sha256() const = 0;
  [[nodiscard]] virtual const DiagnosticNumericSeries *
  first_moment_codebook() const = 0;
  [[nodiscard]] virtual const DiagnosticOptimizerParameterSnapshot *
  parameter_state(std::size_t parameter_index) const = 0;
};

} // namespace kamerton::diagnostics
