#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kamerton::diagnostics {

class CompletedResetBinary32Payload final {
public:
  CompletedResetBinary32Payload(std::vector<std::uint32_t> bits,
                                std::string sha256)
      : bits_(std::move(bits)), sha256_(std::move(sha256)) {}

  [[nodiscard]] std::span<const std::uint32_t> bits() const noexcept {
    return bits_;
  }
  [[nodiscard]] const std::string &sha256() const noexcept { return sha256_; }

  friend bool operator==(const CompletedResetBinary32Payload &,
                         const CompletedResetBinary32Payload &) = default;

private:
  std::vector<std::uint32_t> bits_;
  std::string sha256_;
};

class CompletedResetBytePayload final {
public:
  CompletedResetBytePayload(std::vector<std::byte> bytes, std::string sha256)
      : bytes_(std::move(bytes)), sha256_(std::move(sha256)) {}

  [[nodiscard]] std::span<const std::byte> bytes() const noexcept {
    return bytes_;
  }
  [[nodiscard]] const std::string &sha256() const noexcept { return sha256_; }

  friend bool operator==(const CompletedResetBytePayload &,
                         const CompletedResetBytePayload &) = default;

private:
  std::vector<std::byte> bytes_;
  std::string sha256_;
};

class CompletedResetMomentSnapshot final {
public:
  CompletedResetMomentSnapshot(
      std::string representation_id,
      std::optional<CompletedResetBinary32Payload> binary32,
      std::optional<CompletedResetBytePayload> codes,
      std::optional<CompletedResetBinary32Payload> scales)
      : representation_id_(std::move(representation_id)),
        binary32_(std::move(binary32)), codes_(std::move(codes)),
        scales_(std::move(scales)) {}

  [[nodiscard]] const std::string &representation_id() const noexcept {
    return representation_id_;
  }
  [[nodiscard]] const std::optional<CompletedResetBinary32Payload> &
  binary32() const noexcept {
    return binary32_;
  }
  [[nodiscard]] const std::optional<CompletedResetBytePayload> &
  codes() const noexcept {
    return codes_;
  }
  [[nodiscard]] const std::optional<CompletedResetBinary32Payload> &
  scales() const noexcept {
    return scales_;
  }

  friend bool operator==(const CompletedResetMomentSnapshot &,
                         const CompletedResetMomentSnapshot &) = default;

private:
  std::string representation_id_;
  std::optional<CompletedResetBinary32Payload> binary32_;
  std::optional<CompletedResetBytePayload> codes_;
  std::optional<CompletedResetBinary32Payload> scales_;
};

class CompletedResetParameterSnapshot final {
public:
  CompletedResetParameterSnapshot(std::string canonical_name,
                                  std::vector<std::uint64_t> dimensions,
                                  CompletedResetBinary32Payload parameter,
                                  CompletedResetMomentSnapshot first_moment,
                                  CompletedResetMomentSnapshot second_moment)
      : canonical_name_(std::move(canonical_name)),
        dimensions_(std::move(dimensions)), parameter_(std::move(parameter)),
        first_moment_(std::move(first_moment)),
        second_moment_(std::move(second_moment)) {}

  [[nodiscard]] const std::string &canonical_name() const noexcept {
    return canonical_name_;
  }
  [[nodiscard]] std::span<const std::uint64_t> dimensions() const noexcept {
    return dimensions_;
  }
  [[nodiscard]] const CompletedResetBinary32Payload &
  parameter() const noexcept {
    return parameter_;
  }
  [[nodiscard]] const CompletedResetMomentSnapshot &
  first_moment() const noexcept {
    return first_moment_;
  }
  [[nodiscard]] const CompletedResetMomentSnapshot &
  second_moment() const noexcept {
    return second_moment_;
  }

  friend bool operator==(const CompletedResetParameterSnapshot &,
                         const CompletedResetParameterSnapshot &) = default;

private:
  std::string canonical_name_;
  std::vector<std::uint64_t> dimensions_;
  CompletedResetBinary32Payload parameter_;
  CompletedResetMomentSnapshot first_moment_;
  CompletedResetMomentSnapshot second_moment_;
};

class CompletedResetCohortSnapshot final {
public:
  CompletedResetCohortSnapshot(
      CompletedResetBinary32Payload first_beta_product,
      CompletedResetBinary32Payload second_beta_product,
      std::uint64_t update_count)
      : first_beta_product_(std::move(first_beta_product)),
        second_beta_product_(std::move(second_beta_product)),
        update_count_(update_count) {}

  [[nodiscard]] const CompletedResetBinary32Payload &
  first_beta_product() const noexcept {
    return first_beta_product_;
  }
  [[nodiscard]] const CompletedResetBinary32Payload &
  second_beta_product() const noexcept {
    return second_beta_product_;
  }
  [[nodiscard]] std::uint64_t update_count() const noexcept {
    return update_count_;
  }

  friend bool operator==(const CompletedResetCohortSnapshot &,
                         const CompletedResetCohortSnapshot &) = default;

private:
  CompletedResetBinary32Payload first_beta_product_;
  CompletedResetBinary32Payload second_beta_product_;
  std::uint64_t update_count_;
};

class CompletedResetLedgerEntrySnapshot final {
public:
  // Snapshot API orders block, member, then reset generation.
  // Owner: CPP shared.
  // NOLINTBEGIN(bugprone-easily-swappable-parameters)
  constexpr CompletedResetLedgerEntrySnapshot(std::uint64_t block_number,
                                              std::uint64_t intermediate_index,
                                              std::uint32_t reset_generation)
      // NOLINTEND(bugprone-easily-swappable-parameters)
      : block_number_(block_number), intermediate_index_(intermediate_index),
        reset_generation_(reset_generation) {}

  [[nodiscard]] std::uint64_t block_number() const noexcept {
    return block_number_;
  }
  [[nodiscard]] std::uint64_t intermediate_index() const noexcept {
    return intermediate_index_;
  }
  [[nodiscard]] std::uint32_t reset_generation() const noexcept {
    return reset_generation_;
  }

  friend auto operator<=>(const CompletedResetLedgerEntrySnapshot &,
                          const CompletedResetLedgerEntrySnapshot &) = default;

private:
  std::uint64_t block_number_;
  std::uint64_t intermediate_index_;
  std::uint32_t reset_generation_;
};

class CompletedResetLedgerSnapshot final {
public:
  CompletedResetLedgerSnapshot(
      std::string initialization_identity_sha256,
      std::vector<CompletedResetLedgerEntrySnapshot> entries,
      CompletedResetBytePayload canonical_payload)
      : initialization_identity_sha256_(
            std::move(initialization_identity_sha256)),
        entries_(std::move(entries)),
        canonical_payload_(std::move(canonical_payload)) {}

  [[nodiscard]] const std::string &
  initialization_identity_sha256() const noexcept {
    return initialization_identity_sha256_;
  }
  [[nodiscard]] std::span<const CompletedResetLedgerEntrySnapshot>
  entries() const noexcept {
    return entries_;
  }
  [[nodiscard]] const CompletedResetBytePayload &
  canonical_payload() const noexcept {
    return canonical_payload_;
  }

  friend bool operator==(const CompletedResetLedgerSnapshot &,
                         const CompletedResetLedgerSnapshot &) = default;

private:
  std::string initialization_identity_sha256_;
  std::vector<CompletedResetLedgerEntrySnapshot> entries_;
  CompletedResetBytePayload canonical_payload_;
};

class CompletedResetEventSliceSnapshot final {
public:
  // Event snapshot orders coordinates, cohort, then generation.
  // Owner: CPP shared.
  // NOLINTBEGIN(bugprone-easily-swappable-parameters)
  CompletedResetEventSliceSnapshot(std::uint64_t block_number,
                                   std::uint64_t intermediate_index,
                                   std::uint64_t update_cohort_ordinal,
                                   std::uint32_t reset_generation,
                                   std::string up_projection_row_sha256,
                                   std::string gate_projection_row_sha256,
                                   std::string down_projection_column_sha256)
      // NOLINTEND(bugprone-easily-swappable-parameters)
      : block_number_(block_number), intermediate_index_(intermediate_index),
        update_cohort_ordinal_(update_cohort_ordinal),
        reset_generation_(reset_generation),
        up_projection_row_sha256_(std::move(up_projection_row_sha256)),
        gate_projection_row_sha256_(std::move(gate_projection_row_sha256)),
        down_projection_column_sha256_(
            std::move(down_projection_column_sha256)) {}

  [[nodiscard]] std::uint64_t block_number() const noexcept {
    return block_number_;
  }
  [[nodiscard]] std::uint64_t intermediate_index() const noexcept {
    return intermediate_index_;
  }
  [[nodiscard]] std::uint64_t update_cohort_ordinal() const noexcept {
    return update_cohort_ordinal_;
  }
  [[nodiscard]] std::uint32_t reset_generation() const noexcept {
    return reset_generation_;
  }
  [[nodiscard]] const std::string &up_projection_row_sha256() const noexcept {
    return up_projection_row_sha256_;
  }
  [[nodiscard]] const std::string &gate_projection_row_sha256() const noexcept {
    return gate_projection_row_sha256_;
  }
  [[nodiscard]] const std::string &
  down_projection_column_sha256() const noexcept {
    return down_projection_column_sha256_;
  }

  friend bool operator==(const CompletedResetEventSliceSnapshot &,
                         const CompletedResetEventSliceSnapshot &) = default;

private:
  std::uint64_t block_number_;
  std::uint64_t intermediate_index_;
  std::uint64_t update_cohort_ordinal_;
  std::uint32_t reset_generation_;
  std::string up_projection_row_sha256_;
  std::string gate_projection_row_sha256_;
  std::string down_projection_column_sha256_;
};

struct CompletedResetEventFields final {
  std::string action_identity_sha256;
  std::string initialization_identity_sha256;
  std::optional<std::string> policy_identity_sha256;
  std::string parameter_seed;
  std::string optimizer_variant_id;
  std::string pre_parameter_generation_id;
  std::string post_parameter_generation_id;
  std::string pre_ledger_sha256;
  std::string post_ledger_sha256;

  friend bool operator==(const CompletedResetEventFields &,
                         const CompletedResetEventFields &) = default;
};

class CompletedResetEventSnapshot final {
public:
  CompletedResetEventSnapshot(
      CompletedResetEventFields fields,
      std::vector<CompletedResetEventSliceSnapshot> selected_slices,
      CompletedResetBytePayload canonical_payload)
      : fields_(std::move(fields)),
        selected_slices_(std::move(selected_slices)),
        canonical_payload_(std::move(canonical_payload)) {}

  [[nodiscard]] const CompletedResetEventFields &fields() const noexcept {
    return fields_;
  }
  [[nodiscard]] std::span<const CompletedResetEventSliceSnapshot>
  selected_slices() const noexcept {
    return selected_slices_;
  }
  [[nodiscard]] const CompletedResetBytePayload &
  canonical_payload() const noexcept {
    return canonical_payload_;
  }

  friend bool operator==(const CompletedResetEventSnapshot &,
                         const CompletedResetEventSnapshot &) = default;

private:
  CompletedResetEventFields fields_;
  std::vector<CompletedResetEventSliceSnapshot> selected_slices_;
  CompletedResetBytePayload canonical_payload_;
};

struct CompletedResetStateFields final {
  std::string schema_id;
  std::string configuration_sha256;
  std::string parameter_generation_id;
  std::string optimizer_variant_id;

  friend bool operator==(const CompletedResetStateFields &,
                         const CompletedResetStateFields &) = default;
};

class CompletedResetStateSnapshot final {
public:
  static constexpr std::string_view schema_id =
      "kamerton.educational-completed-reset-snapshot/v1";

  CompletedResetStateSnapshot(
      CompletedResetStateFields fields,
      std::vector<CompletedResetParameterSnapshot> parameters,
      CompletedResetCohortSnapshot cohorts, CompletedResetLedgerSnapshot ledger,
      std::optional<CompletedResetEventSnapshot> last_reset_event)
      : fields_(std::move(fields)), parameters_(std::move(parameters)),
        cohorts_(std::move(cohorts)), ledger_(std::move(ledger)),
        last_reset_event_(std::move(last_reset_event)) {}

  [[nodiscard]] const CompletedResetStateFields &fields() const noexcept {
    return fields_;
  }
  [[nodiscard]] std::span<const CompletedResetParameterSnapshot>
  parameters() const noexcept {
    return parameters_;
  }
  [[nodiscard]] const CompletedResetCohortSnapshot &cohorts() const noexcept {
    return cohorts_;
  }
  [[nodiscard]] const CompletedResetLedgerSnapshot &ledger() const noexcept {
    return ledger_;
  }
  [[nodiscard]] const std::optional<CompletedResetEventSnapshot> &
  last_reset_event() const noexcept {
    return last_reset_event_;
  }

  friend bool operator==(const CompletedResetStateSnapshot &,
                         const CompletedResetStateSnapshot &) = default;

private:
  CompletedResetStateFields fields_;
  std::vector<CompletedResetParameterSnapshot> parameters_;
  CompletedResetCohortSnapshot cohorts_;
  CompletedResetLedgerSnapshot ledger_;
  std::optional<CompletedResetEventSnapshot> last_reset_event_;
};

} // namespace kamerton::diagnostics
