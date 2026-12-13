#pragma once

#include <compare>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/configuration/parameter_shape_plan.hpp"

namespace kamerton::contracts::optimizer_reset {

inline constexpr std::uint32_t maximum_neuron_reset_generation = 30'023'997U;
inline constexpr std::string_view configuration_identity =
    "kamerton:configuration:1.0";
inline constexpr std::string_view material_provider_identity =
    "kamerton:reset-material-provider:1.0";
inline constexpr std::string_view material_route_identity =
    "kamerton:prng:neuron-reset-weight-slices:1";

/** Backend-free dimensions needed to authenticate reset artifact records. */
struct ModelDimensions final {
  std::uint64_t block_count;
  std::uint64_t model_width;
  std::uint64_t intermediate_width;
};

/** One untrusted block-intermediate coordinate carried by a reset record. */
struct Coordinate final {
  std::uint64_t block_number;
  std::uint64_t intermediate_index;

  friend auto operator<=>(const Coordinate &, const Coordinate &) = default;
};

/** One derived selection represented at an optimizer artifact boundary. */
struct Selection final {
  Coordinate coordinate;
  std::uint64_t update_cohort_ordinal;
  std::uint32_t neuron_reset_generation;

  friend bool operator==(const Selection &, const Selection &) = default;
};

/** One represented sparse reset-generation entry. */
struct LedgerEntry final {
  Coordinate coordinate;
  std::uint32_t neuron_reset_generation;

  friend bool operator==(const LedgerEntry &, const LedgerEntry &) = default;
};

/** Canonical ledger document values, without engine transition policy. */
struct Ledger final {
  std::string initialization_event_identity_sha256;
  std::vector<LedgerEntry> entries;

  friend bool operator==(const Ledger &, const Ledger &) = default;
};

/** Pure result of advancing an authenticated ledger and coordinate set. */
struct LedgerAdvance final {
  Ledger ledger;
  std::vector<Selection> selections;
};

enum class TensorAxis : std::uint8_t { row, column };

/** One untrusted reset tensor payload and its represented binding. */
struct TensorMaterial final {
  std::string parameter_name;
  TensorAxis axis;
  std::uint64_t fixed_index;
  std::uint64_t extent;
  std::vector<std::byte> payload;
  std::string payload_sha256;

  friend bool operator==(const TensorMaterial &,
                         const TensorMaterial &) = default;
};

/** Borrowed representation used only during bounded payload authentication. */
struct TensorMaterialView final {
  std::string_view parameter_name;
  TensorAxis axis;
  std::uint64_t fixed_index;
  std::uint64_t extent;
  std::span<const std::byte> payload;
  std::string_view payload_sha256;
};

/** One provider-returned three-tensor record. */
struct SliceMaterial final {
  Selection selection{};
  TensorMaterial up_projection_row;
  TensorMaterial gate_projection_row;
  TensorMaterial down_projection_column;

  friend bool operator==(const SliceMaterial &,
                         const SliceMaterial &) = default;
};

/** One event slice after semantic reset validation. */
struct EventSlice final {
  Selection selection{};
  std::string up_projection_row_sha256;
  std::string gate_projection_row_sha256;
  std::string down_projection_column_sha256;
};

/** Values encoded by the fixed neuron-reset-event schema. */
struct Event final {
  std::string action_identity_sha256;
  std::string initialization_event_identity_sha256;
  std::optional<std::string> policy_identity_sha256;
  std::string parameter_seed;
  std::string optimizer_variant;
  std::vector<EventSlice> selected_slices;
  std::string pre_parameter_generation_id;
  std::string post_parameter_generation_id;
  std::string pre_generation_ledger_sha256;
  std::string post_generation_ledger_sha256;
};

/** Exact expected binding for one represented reset tensor. */
struct TensorMaterialExpectation final {
  std::string parameter_name;
  TensorAxis axis;
  std::uint64_t fixed_index;
  std::uint64_t extent;
};

/** Exact optimizer-derived request delivered to the material provider. */
struct MaterialRequest final {
  std::string configuration_identity;
  std::string configuration_sha256;
  std::string current_parameter_generation_id;
  std::string parameter_seed_identity;
  std::string initialization_lineage_identity_sha256;
  std::vector<Selection> selections;
  std::string prng_semantics_id;

  friend bool operator==(const MaterialRequest &,
                         const MaterialRequest &) = default;
};

/** Complete provider response with an exact request echo and route binding. */
struct MaterialResult final {
  MaterialRequest request;
  std::string provider_identity;
  std::string seed_identity;
  std::string route_identity;
  std::string initialization_lineage_identity_sha256;
  std::vector<SliceMaterial> slices;
};

/** Consumer-owned port for exact ephemeral reset weights. */
class MaterialProvider : public configuration::PolymorphicPortBase {
public:
  [[nodiscard]] virtual MaterialResult
  materialize(const MaterialRequest &request) const = 0;
};

/** Authenticated decoded three-tensor slice for one selected reset neuron. */
struct AuthenticatedSlice final {
  Selection selection{};
  std::vector<float> up_projection_row;
  std::vector<float> gate_projection_row;
  std::vector<float> down_projection_column;
};

} // namespace kamerton::contracts::optimizer_reset
