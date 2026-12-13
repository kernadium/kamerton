#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/diagnostics/snapshot.hpp"

namespace kamerton::kokkos::engine {
class InitializedEngine;
}

namespace kamerton::kokkos::runner {

/**
 * Owned diagnostic projection of one authenticated resident parameter
 * generation. Construction is an explicit diagnostic readback boundary.
 */
class EngineSnapshot final
    : public ::kamerton::diagnostics::ReadOnlyDiagnosticEngineSnapshot {
public:
  EngineSnapshot(
      const ::kamerton::configuration::AdmittedConfiguration &configuration,
      const engine::InitializedEngine &engine);

  EngineSnapshot(const EngineSnapshot &) = delete;
  EngineSnapshot &operator=(const EngineSnapshot &) = delete;
  EngineSnapshot(EngineSnapshot &&) = delete;
  EngineSnapshot &operator=(EngineSnapshot &&) = delete;
  ~EngineSnapshot() override = default;

  [[nodiscard]] std::string_view configuration_sha256() const override {
    return configuration_sha256_;
  }
  [[nodiscard]] std::string_view parameter_generation_id() const override {
    return parameter_generation_id_;
  }
  [[nodiscard]] std::string_view snapshot_identity_sha256() const override {
    return snapshot_identity_sha256_;
  }
  [[nodiscard]] const ::kamerton::diagnostics::DiagnosticNumericSeries *
  parameter_gradient(std::size_t /*parameter_index*/) const override {
    return nullptr;
  }
  [[nodiscard]] const ::kamerton::diagnostics::DiagnosticNumericSeries *
  per_sample_losses() const override {
    return nullptr;
  }
  [[nodiscard]] const ::kamerton::diagnostics::DiagnosticNumericMatrix *
  layer_signal(std::size_t /*layer_ordinal*/,
               ::kamerton::diagnostics::DiagnosticLayerSignal /*signal*/)
      const override {
    return nullptr;
  }
  [[nodiscard]] const ::kamerton::diagnostics::DiagnosticNumericMatrix *
  neuron_signal(std::size_t /*block_number*/,
                ::kamerton::diagnostics::DiagnosticNeuronSignal /*signal*/)
      const override {
    return nullptr;
  }
  [[nodiscard]] const ::kamerton::diagnostics::DiagnosticNumericSeries *
  parameter(std::size_t parameter_index) const override;

private:
  std::string configuration_sha256_;
  std::string parameter_generation_id_;
  std::string snapshot_identity_sha256_;
  std::vector<::kamerton::diagnostics::DiagnosticNumericSeries> parameters_;
};

} // namespace kamerton::kokkos::runner
