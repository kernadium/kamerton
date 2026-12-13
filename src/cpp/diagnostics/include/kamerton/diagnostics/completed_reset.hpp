#pragma once

#include "kamerton/configuration/initialization.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/configuration/parameter_shape_plan.hpp"
#include "kamerton/diagnostics/completed_reset_snapshot.hpp"
#include "kamerton/diagnostics/error.hpp"
#include "kamerton/diagnostics/reset_plan.hpp"

namespace kamerton::diagnostics {
namespace detail {
class CompletedResetAccess;
}

class CompletedResetSnapshotSource : public DiagnosticPolymorphicPort {
public:
  [[nodiscard]] virtual std::optional<CompletedResetStateSnapshot>
  capture_authenticated() const = 0;
};

class CompletedResetMaterialReplayRequest final {
public:
  [[nodiscard]] std::string_view configuration_sha256() const noexcept {
    return configuration_sha256_;
  }
  [[nodiscard]] std::string_view
  current_parameter_generation_id() const noexcept {
    return current_parameter_generation_id_;
  }
  [[nodiscard]] std::string_view parameter_seed() const noexcept {
    return parameter_seed_;
  }
  [[nodiscard]] std::string_view
  initialization_identity_sha256() const noexcept {
    return initialization_identity_sha256_;
  }
  [[nodiscard]] std::span<const CompletedResetEventSliceSnapshot>
  selected_slices() const noexcept {
    return selected_slices_;
  }

private:
  friend class detail::CompletedResetAccess;
  // Private replay constructor follows the authenticated identity order.
  // Owner: CPP shared.
  // NOLINTBEGIN(bugprone-easily-swappable-parameters)
  CompletedResetMaterialReplayRequest(
      std::string_view configuration_sha256,
      std::string_view current_parameter_generation_id,
      std::string_view parameter_seed,
      std::string_view initialization_identity_sha256,
      std::span<const CompletedResetEventSliceSnapshot> selected_slices)
      // NOLINTEND(bugprone-easily-swappable-parameters)
      : configuration_sha256_(configuration_sha256),
        current_parameter_generation_id_(current_parameter_generation_id),
        parameter_seed_(parameter_seed),
        initialization_identity_sha256_(initialization_identity_sha256),
        selected_slices_(selected_slices) {}

  std::string_view configuration_sha256_;
  std::string_view current_parameter_generation_id_;
  std::string_view parameter_seed_;
  std::string_view initialization_identity_sha256_;
  std::span<const CompletedResetEventSliceSnapshot> selected_slices_;
};

class CompletedResetMaterialSlice final {
public:
  CompletedResetMaterialSlice(
      CompletedResetEventSliceSnapshot selection,
      CompletedResetBinary32Payload up_projection_row,
      CompletedResetBinary32Payload gate_projection_row,
      CompletedResetBinary32Payload down_projection_column,
      std::string up_projection_event_sha256,
      std::string gate_projection_event_sha256,
      std::string down_projection_event_sha256)
      : selection_(std::move(selection)),
        up_projection_row_(std::move(up_projection_row)),
        gate_projection_row_(std::move(gate_projection_row)),
        down_projection_column_(std::move(down_projection_column)),
        up_projection_event_sha256_(std::move(up_projection_event_sha256)),
        gate_projection_event_sha256_(std::move(gate_projection_event_sha256)),
        down_projection_event_sha256_(std::move(down_projection_event_sha256)) {
  }

  [[nodiscard]] const CompletedResetEventSliceSnapshot &selection() const {
    return selection_;
  }
  [[nodiscard]] const CompletedResetBinary32Payload &up_projection_row() const {
    return up_projection_row_;
  }
  [[nodiscard]] const CompletedResetBinary32Payload &
  gate_projection_row() const {
    return gate_projection_row_;
  }
  [[nodiscard]] const CompletedResetBinary32Payload &
  down_projection_column() const {
    return down_projection_column_;
  }
  [[nodiscard]] const std::string &up_projection_event_sha256() const noexcept {
    return up_projection_event_sha256_;
  }
  [[nodiscard]] const std::string &
  gate_projection_event_sha256() const noexcept {
    return gate_projection_event_sha256_;
  }
  [[nodiscard]] const std::string &
  down_projection_event_sha256() const noexcept {
    return down_projection_event_sha256_;
  }

private:
  CompletedResetEventSliceSnapshot selection_;
  CompletedResetBinary32Payload up_projection_row_;
  CompletedResetBinary32Payload gate_projection_row_;
  CompletedResetBinary32Payload down_projection_column_;
  std::string up_projection_event_sha256_;
  std::string gate_projection_event_sha256_;
  std::string down_projection_event_sha256_;
};

class CompletedResetMaterialReplay : public DiagnosticPolymorphicPort {
public:
  [[nodiscard]] virtual std::optional<std::vector<CompletedResetMaterialSlice>>
  replay(const CompletedResetMaterialReplayRequest &request) const = 0;
};

enum class CompletedResetMomentKind : std::uint8_t { first, second };

// Replay-call borrows retain the descriptor and immutable before-snapshot.
// Owner: CPP shared.
// NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
class CompletedResetQ8ReplayRequest final {
public:
  [[nodiscard]] const configuration::ParameterShapeDescriptor &
  parameter() const noexcept {
    return parameter_;
  }
  [[nodiscard]] CompletedResetMomentKind moment_kind() const noexcept {
    return moment_kind_;
  }
  [[nodiscard]] const CompletedResetMomentSnapshot &before() const noexcept {
    return before_;
  }
  [[nodiscard]] std::span<const std::uint8_t>
  selected_elements() const noexcept {
    return selected_elements_;
  }

private:
  friend class detail::CompletedResetAccess;
  CompletedResetQ8ReplayRequest(
      const configuration::ParameterShapeDescriptor &parameter,
      CompletedResetMomentKind moment_kind,
      const CompletedResetMomentSnapshot &before,
      std::span<const std::uint8_t> selected_elements)
      : parameter_(parameter), moment_kind_(moment_kind), before_(before),
        selected_elements_(selected_elements) {}

  const configuration::ParameterShapeDescriptor &parameter_;
  CompletedResetMomentKind moment_kind_;
  const CompletedResetMomentSnapshot &before_;
  std::span<const std::uint8_t> selected_elements_;
};
// NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

class CompletedResetQ8Replay : public DiagnosticPolymorphicPort {
public:
  [[nodiscard]] virtual std::optional<CompletedResetMomentSnapshot>
  replay(const CompletedResetQ8ReplayRequest &request) const = 0;
};

class CompletedResetValidation final {
public:
  [[nodiscard]] const std::string &
  pre_parameter_generation_id() const noexcept {
    return pre_parameter_generation_id_;
  }
  [[nodiscard]] const std::string &
  post_parameter_generation_id() const noexcept {
    return post_parameter_generation_id_;
  }
  [[nodiscard]] const std::string &reset_event_sha256() const noexcept {
    return reset_event_sha256_;
  }
  [[nodiscard]] std::size_t validated_selection_count() const noexcept {
    return validated_selection_count_;
  }

private:
  friend class detail::CompletedResetAccess;
  CompletedResetValidation(std::string pre_parameter_generation_id,
                           std::string post_parameter_generation_id,
                           std::string reset_event_sha256,
                           std::size_t validated_selection_count)
      : pre_parameter_generation_id_(std::move(pre_parameter_generation_id)),
        post_parameter_generation_id_(std::move(post_parameter_generation_id)),
        reset_event_sha256_(std::move(reset_event_sha256)),
        validated_selection_count_(validated_selection_count) {}

  std::string pre_parameter_generation_id_;
  std::string post_parameter_generation_id_;
  std::string reset_event_sha256_;
  std::size_t validated_selection_count_;
};

/** Independently authenticates a completed reset without mutating live state.
 */
[[nodiscard]] CompletedResetValidation validate_completed_reset(
    const configuration::AdmittedConfiguration &configuration,
    const configuration::AuthenticatedInitializationRecord &initialization,
    const DiagnosticResetPlan &reset_plan,
    std::string_view expected_action_identity_sha256,
    const CompletedResetSnapshotSource &before,
    const CompletedResetSnapshotSource &after,
    const CompletedResetMaterialReplay &material_replay,
    const CompletedResetQ8Replay &q8_replay);

} // namespace kamerton::diagnostics
