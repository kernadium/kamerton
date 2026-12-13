#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "kamerton/configuration/checked_arithmetic.hpp"
#include "kamerton/configuration/model_configuration.hpp"
#include "kamerton/configuration/tensor_shape.hpp"

namespace kamerton::configuration {

enum class ParameterKind : std::uint8_t {
  matrix_weight,
  normalization_scale,
  bias,
};

enum class GraphParameterRole : std::uint8_t {
  input_projection_weight,
  block_normalization_scale,
  block_up_projection_weight,
  block_gate_projection_weight,
  block_down_projection_weight,
  final_normalization_scale,
  output_projection_weight,
  output_projection_bias,
};

[[nodiscard]] std::string_view identifier(ParameterKind value);
[[nodiscard]] std::string_view identifier(GraphParameterRole value);

/** Exact canonical GRAPH-001 parameter name. */
class ParameterName final {
public:
  explicit ParameterName(std::string canonical_name);

  [[nodiscard]] const std::string &canonical_name() const noexcept {
    return canonical_name_;
  }

  friend bool operator==(const ParameterName &,
                         const ParameterName &) = default;

private:
  std::string canonical_name_;
};

/** One exact five-field parameter-shape descriptor. */
class ParameterShapeDescriptor final {
public:
  ParameterShapeDescriptor(ParameterName name, TensorShape shape,
                           ParameterKind kind, GraphParameterRole graph_role,
                           std::optional<std::uint32_t> block_ordinal);

  [[nodiscard]] const ParameterName &name() const noexcept { return name_; }
  [[nodiscard]] const TensorShape &shape() const noexcept { return shape_; }
  [[nodiscard]] ParameterKind kind() const noexcept { return kind_; }
  [[nodiscard]] GraphParameterRole graph_role() const noexcept {
    return graph_role_;
  }
  [[nodiscard]] std::optional<std::uint32_t> block_ordinal() const noexcept {
    return block_ordinal_;
  }

  friend bool operator==(const ParameterShapeDescriptor &,
                         const ParameterShapeDescriptor &) = default;

private:
  ParameterName name_;
  TensorShape shape_;
  ParameterKind kind_;
  GraphParameterRole graph_role_;
  std::optional<std::uint32_t> block_ordinal_;
};

/** Lazy immutable sequence in exact GRAPH-001 parameter order. */
class ParameterShapePlan final {
public:
  using size_type = std::uint64_t;

  class ConstIterator final {
  public:
    using difference_type = std::int64_t;
    using iterator_category = std::forward_iterator_tag;
    using iterator_concept = std::forward_iterator_tag;
    using value_type = ParameterShapeDescriptor;

    ConstIterator() noexcept = default;

    [[nodiscard]] value_type operator*() const;
    ConstIterator &operator++();
    ConstIterator operator++(int);

    friend bool operator==(const ConstIterator &,
                           const ConstIterator &) = default;

  private:
    friend class ParameterShapePlan;
    ConstIterator(const ParameterShapePlan *plan, size_type logical_index)
        : plan_(plan), logical_index_(logical_index) {}

    const ParameterShapePlan *plan_ = nullptr;
    size_type logical_index_ = 0U;
  };

  [[nodiscard]] size_type size() const;
  [[nodiscard]] ParameterShapeDescriptor at(size_type logical_index) const;
  [[nodiscard]] ParameterShapeDescriptor
  operator[](size_type logical_index) const {
    return at(logical_index);
  }
  [[nodiscard]] ConstIterator begin() const { return ConstIterator(this, 0U); }
  [[nodiscard]] ConstIterator end() const {
    return ConstIterator(this, size());
  }
  [[nodiscard]] const ModelConfiguration &model_configuration() const noexcept {
    return model_configuration_;
  }

private:
  enum class BlockDescriptorPosition : std::uint8_t {
    normalization_scale,
    up_projection_weight,
    gate_projection_weight,
    down_projection_weight,
  };

  friend ParameterShapePlan
  plan_parameter_shapes(const ModelConfiguration &model_configuration);

  explicit ParameterShapePlan(ModelConfiguration model_configuration)
      : model_configuration_(model_configuration) {}

  [[nodiscard]] ParameterShapeDescriptor
  block_descriptor(std::uint32_t block_ordinal,
                   BlockDescriptorPosition position) const;

  ModelConfiguration model_configuration_;
};

static_assert(std::forward_iterator<ParameterShapePlan::ConstIterator>);
static_assert(std::ranges::forward_range<ParameterShapePlan>);
static_assert(std::is_standard_layout_v<ParameterShapePlan>);
static_assert(sizeof(ParameterShapePlan) == sizeof(ModelConfiguration));

/** Derives an O(1)-memory, index-stable parameter plan from validated input. */
[[nodiscard]] ParameterShapePlan
plan_parameter_shapes(const ModelConfiguration &model_configuration);

template <typename ErrorFactory>
[[nodiscard]] std::size_t
checked_native_extent(std::uint64_t value, std::string_view role,
                      const ErrorFactory &error_factory) {
  if (value >
      static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw error_factory(std::string(role) + " exceeds native size");
  }
  return static_cast<std::size_t>(value);
}

[[nodiscard]] std::optional<std::string>
try_format_graph_block_prefix(std::uint64_t block_ordinal);

template <typename ErrorFactory>
[[nodiscard]] std::string
format_graph_block_prefix(std::uint64_t block_ordinal,
                          const ErrorFactory &error_factory) {
  if (std::optional<std::string> prefix =
          try_format_graph_block_prefix(block_ordinal);
      prefix.has_value()) {
    return std::move(*prefix);
  }
  throw error_factory();
}

[[nodiscard]] std::uint64_t
update_cohort_count(const ModelConfiguration &model_configuration) noexcept;

struct ActivationCachePlanBounds final {
  std::uint64_t record_count = 0U;
  std::uint64_t maximum_elements = 0U;
  std::size_t maximum_name_bytes = 0U;
};

[[nodiscard]] ActivationCachePlanBounds
activation_cache_plan_bounds(const ModelConfiguration &model,
                             const WorkloadConfiguration &workload,
                             std::uint64_t records_per_block);

[[nodiscard]] bool
is_lowercase_sha256_identity(std::string_view value) noexcept;
[[nodiscard]] bool is_valid_batch_identity(std::string_view identity) noexcept;

template <auto LastCode, std::size_t Count>
[[nodiscard]] std::string_view
enum_name(decltype(LastCode) code,
          const std::array<std::string_view, Count> &names,
          std::string_view invalid_message =
              "engine error code is outside the registry") {
  static_assert(static_cast<std::size_t>(LastCode) + 1U == Count);
  const auto index = static_cast<std::size_t>(code);
  if (index >= Count) {
    throw std::invalid_argument(std::string(invalid_message));
  }
  return names.at(index);
}

template <typename ErrorCode, auto IdentifierFn>
class BasicCodedError final : public std::runtime_error {
public:
  BasicCodedError(ErrorCode code, std::string_view message)
      : std::runtime_error(std::string(message)), code_(code) {
    static_cast<void>(IdentifierFn(code));
  }

  [[nodiscard]] ErrorCode code() const noexcept { return code_; }

private:
  ErrorCode code_;
};

template <typename ErrorType, auto InvalidCode>
class BasicParameterGenerationIdentity final {
public:
  explicit BasicParameterGenerationIdentity(std::string value)
      : value_(std::move(value)) {
    if (!is_lowercase_sha256_identity(value_)) {
      throw ErrorType(
          InvalidCode,
          "parameter generation identity must be lowercase SHA-256");
    }
  }

  [[nodiscard]] const std::string &value() const & noexcept { return value_; }
  [[nodiscard]] const std::string &value() const && = delete;

  friend bool operator==(const BasicParameterGenerationIdentity &,
                         const BasicParameterGenerationIdentity &) = default;

private:
  std::string value_;
};

class MoveOnlyOwnerBase {
public:
  MoveOnlyOwnerBase(const MoveOnlyOwnerBase &) = delete;
  MoveOnlyOwnerBase &operator=(const MoveOnlyOwnerBase &) = delete;

protected:
  MoveOnlyOwnerBase() = default;
  MoveOnlyOwnerBase(MoveOnlyOwnerBase &&) noexcept = default;
  MoveOnlyOwnerBase &operator=(MoveOnlyOwnerBase &&) noexcept = default;
  ~MoveOnlyOwnerBase() = default;
};

/** Non-copyable, non-movable polymorphic consumer port base. */
class PolymorphicPortBase {
public:
  PolymorphicPortBase(const PolymorphicPortBase &) = delete;
  PolymorphicPortBase &operator=(const PolymorphicPortBase &) = delete;
  PolymorphicPortBase(PolymorphicPortBase &&) = delete;
  PolymorphicPortBase &operator=(PolymorphicPortBase &&) = delete;
  virtual ~PolymorphicPortBase() = default;

protected:
  PolymorphicPortBase() = default;
};

template <typename ArtifactType>
class BasicEngineStateDump final : public MoveOnlyOwnerBase {
public:
  BasicEngineStateDump(std::vector<std::byte> bytes, ArtifactType artifact)
      : bytes_(std::move(bytes)), artifact_(std::move(artifact)) {}

  [[nodiscard]] const ArtifactType &artifact() const & noexcept {
    return artifact_;
  }
  [[nodiscard]] const ArtifactType &artifact() const && = delete;
  [[nodiscard]] std::span<const std::byte> bytes() const & noexcept {
    return bytes_;
  }
  [[nodiscard]] std::span<const std::byte> bytes() const && = delete;

private:
  std::vector<std::byte> bytes_;
  ArtifactType artifact_;
};

struct RegistryInventoryMessages final {
  std::string_view count_mismatch =
      "engine-state registry count disagrees with its parameter plan";
  std::string_view descriptor_mismatch =
      "engine-state registry descriptor disagrees with its parameter plan";
};

template <typename Registry, typename ErrorType, auto MismatchCode>
void require_parameter_registry_inventory(
    const ParameterShapePlan &plan, const Registry &registry,
    RegistryInventoryMessages messages = {}) {
  const auto fail = [](std::string_view message) {
    if constexpr (std::is_constructible_v<ErrorType, decltype(MismatchCode),
                                          std::string_view>) {
      throw ErrorType(MismatchCode, message);
    } else {
      throw ErrorType(MismatchCode, std::string(message));
    }
  };
  if (registry.entries().size() != plan.size()) {
    fail(messages.count_mismatch);
  }
  std::size_t entry_index = 0U;
  for (const ParameterShapeDescriptor descriptor : plan) {
    const auto &entry = registry.entries()[entry_index];
    if (entry.descriptor() != descriptor) {
      fail(messages.descriptor_mismatch);
    }
    if constexpr (requires { entry.view(); }) {
      static_cast<void>(entry.view());
    }
    ++entry_index;
  }
}

[[nodiscard]] inline TensorShape batch_matrix_shape(std::uint64_t batch_size,
                                                    std::int32_t width) {
  return TensorShape(std::array{batch_size, static_cast<std::uint64_t>(width)});
}

template <typename Consumer>
void visit_parameter_prototypes(const ParameterShapePlan &plan,
                                Consumer consume) {
  const ModelConfiguration &model = plan.model_configuration();
  consume(plan[0U], std::uint64_t{1U});
  const auto blocks = static_cast<std::uint64_t>(model.block_count());
  for (std::uint64_t index = 1U; index <= 4U; ++index) {
    consume(plan[index], blocks);
  }
  const auto terminal = 1U + (4U * blocks);
  consume(plan[terminal], std::uint64_t{1U});
  consume(plan[terminal + 1U], std::uint64_t{1U});
  if (model.output_bias()) {
    consume(plan[terminal + 2U], std::uint64_t{1U});
  }
}

template <typename Consumer>
void visit_parameter_prototypes(const ModelConfiguration &model,
                                Consumer consume) {
  visit_parameter_prototypes(plan_parameter_shapes(model), std::move(consume));
}

class ParameterDescriptorEntryBase {
public:
  [[nodiscard]] const ParameterShapeDescriptor &descriptor() const & noexcept {
    return descriptor_;
  }
  [[nodiscard]] const ParameterShapeDescriptor &descriptor() const && = delete;
  [[nodiscard]] const std::string &canonical_name() const & noexcept {
    return descriptor_.name().canonical_name();
  }
  [[nodiscard]] const std::string &canonical_name() const && = delete;
  [[nodiscard]] const TensorShape &shape() const & noexcept {
    return descriptor_.shape();
  }
  [[nodiscard]] const TensorShape &shape() const && = delete;

protected:
  explicit ParameterDescriptorEntryBase(ParameterShapeDescriptor descriptor)
      : descriptor_(std::move(descriptor)) {}
  ParameterDescriptorEntryBase(const ParameterDescriptorEntryBase &) = default;
  ParameterDescriptorEntryBase &
  operator=(const ParameterDescriptorEntryBase &) = default;
  ParameterDescriptorEntryBase(ParameterDescriptorEntryBase &&) noexcept =
      default;
  ParameterDescriptorEntryBase &
  operator=(ParameterDescriptorEntryBase &&) noexcept = default;
  ~ParameterDescriptorEntryBase() = default;

private:
  ParameterShapeDescriptor descriptor_;
};

template <typename Entry>
class CanonicalEntryRegistryBase : public MoveOnlyOwnerBase {
public:
  CanonicalEntryRegistryBase(const CanonicalEntryRegistryBase &) = delete;
  CanonicalEntryRegistryBase &
  operator=(const CanonicalEntryRegistryBase &) = delete;

  [[nodiscard]] std::span<const Entry> entries() const & noexcept {
    return entries_;
  }
  [[nodiscard]] std::span<const Entry> entries() const && = delete;
  [[nodiscard]] const Entry *
  find(std::string_view canonical_name) const & noexcept {
    for (const Entry &entry : entries_) {
      if (entry.canonical_name() == canonical_name) {
        return &entry;
      }
    }
    return nullptr;
  }
  [[nodiscard]] const Entry *
  find(std::string_view canonical_name) const && = delete;

protected:
  explicit CanonicalEntryRegistryBase(std::vector<Entry> entries)
      : entries_(std::move(entries)) {}
  CanonicalEntryRegistryBase(CanonicalEntryRegistryBase &&) noexcept = default;
  CanonicalEntryRegistryBase &
  operator=(CanonicalEntryRegistryBase &&) noexcept = default;
  ~CanonicalEntryRegistryBase() = default;

private:
  std::vector<Entry> entries_;
};

template <typename Generation, typename ErrorType, auto InvalidSha256Code>
class EngineStateArtifactBase {
public:
  [[nodiscard]] std::uint64_t byte_count() const noexcept {
    return byte_count_;
  }
  [[nodiscard]] const std::string &sha256() const & noexcept { return sha256_; }
  [[nodiscard]] const std::string &sha256() const && = delete;
  [[nodiscard]] const Generation &
  parameter_generation_identity() const & noexcept {
    return parameter_generation_;
  }
  [[nodiscard]] const Generation &
  parameter_generation_identity() const && = delete;

protected:
  EngineStateArtifactBase(std::uint64_t byte_count, std::string sha256,
                          Generation parameter_generation,
                          std::string parameter_fingerprint,
                          std::string_view invalid_sha256_message)
      : byte_count_(byte_count), sha256_(std::move(sha256)),
        parameter_generation_(std::move(parameter_generation)),
        parameter_fingerprint_(std::move(parameter_fingerprint)) {
    if (!is_lowercase_sha256_identity(sha256_) ||
        !is_lowercase_sha256_identity(parameter_fingerprint_)) {
      throw ErrorType(InvalidSha256Code, invalid_sha256_message);
    }
  }
  EngineStateArtifactBase(const EngineStateArtifactBase &) = default;
  EngineStateArtifactBase &operator=(const EngineStateArtifactBase &) = default;
  EngineStateArtifactBase(EngineStateArtifactBase &&) noexcept = default;
  EngineStateArtifactBase &
  operator=(EngineStateArtifactBase &&) noexcept = default;
  ~EngineStateArtifactBase() = default;

  [[nodiscard]] const std::string &fingerprint_text() const & noexcept {
    return parameter_fingerprint_;
  }

private:
  std::uint64_t byte_count_;
  std::string sha256_;
  Generation parameter_generation_;
  std::string parameter_fingerprint_;
};

template <typename Derived, typename Registry, typename Generation,
          typename ExecutionConfig>
class EngineConfigurationOwnerMixin {
public:
  EngineConfigurationOwnerMixin(const EngineConfigurationOwnerMixin &) = delete;
  EngineConfigurationOwnerMixin &
  operator=(const EngineConfigurationOwnerMixin &) = delete;

  [[nodiscard]] const Registry &parameter_registry() const & noexcept {
    return derived().parameter_registry_;
  }
  [[nodiscard]] const Registry &parameter_registry() const && = delete;
  [[nodiscard]] const Generation &
  parameter_generation_identity() const & noexcept {
    return derived().parameter_registry_.generation_identity();
  }
  [[nodiscard]] const Generation &
  parameter_generation_identity() const && = delete;
  [[nodiscard]] const ModelConfiguration &
  model_configuration() const & noexcept {
    return derived().model_configuration_;
  }
  [[nodiscard]] const ModelConfiguration &
  model_configuration() const && = delete;
  [[nodiscard]] const ExecutionConfig &
  execution_configuration() const & noexcept {
    return derived().execution_configuration_;
  }
  [[nodiscard]] const ExecutionConfig &
  execution_configuration() const && = delete;

private:
  friend Derived;
  EngineConfigurationOwnerMixin() = default;
  EngineConfigurationOwnerMixin(EngineConfigurationOwnerMixin &&) noexcept =
      default;
  EngineConfigurationOwnerMixin &
  operator=(EngineConfigurationOwnerMixin &&) noexcept = default;
  ~EngineConfigurationOwnerMixin() = default;

  [[nodiscard]] const Derived &derived() const noexcept {
    return static_cast<const Derived &>(*this);
  }
};

template <typename ExecutionConfig, typename NumericType, typename ErrorFactory>
void require_fp32_master_graph_profile(
    const ExecutionConfig &execution,
    std::optional<NumericType> expected_compute,
    const ErrorFactory &refuse_error) {
  const NumericType compute = execution.data_types().compute;
  const bool valid_compute =
      expected_compute.has_value()
          ? compute == *expected_compute
          : (compute == NumericType::fp32 || compute == NumericType::bf16);
  if (execution.data_types().master != NumericType::fp32 || !valid_compute ||
      execution.data_types().storage != compute ||
      execution.data_types().accumulation != NumericType::fp32) {
    throw refuse_error();
  }
}

} // namespace kamerton::configuration
