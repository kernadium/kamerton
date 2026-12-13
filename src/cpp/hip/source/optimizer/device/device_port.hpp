#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kamerton/optimizer/representation/optimizer_layout.hpp"

/**
 * The backend-free typed device-operation port that cpp_hip's optim facade owns
 * under ARCH-001 optimizer_device_ports (port_owner). The backend adapter
 * implements it, the runner composes it, and the optimizer host derives every
 * request from OPT-STATE-001 and OPT-AGE-001. These are internal
 * implementation types, not public semantic structures. No device address,
 * runtime handle or vendor type crosses this boundary.
 */
namespace kamerton::hip::optimizer::device_port {

/** The storage_domain raw buffer element types cpp_hip implements. bf16 has no
 * member: an unimplemented device storage route cannot be requested. */
enum class StorageElement : std::uint8_t {
  binary32,
  unsigned8,
};

[[nodiscard]] constexpr std::uint64_t
element_byte_count(StorageElement element) noexcept {
  return element == StorageElement::binary32 ? 4U : 1U;
}

enum class DevicePortErrorCode : std::uint8_t {
  view_rejected,
  signature_mismatch,
  allocation_failed,
  transfer_failed,
  launch_failed,
  completion_failed,
  extent_unrepresentable,
};

class DevicePortError final : public std::runtime_error {
public:
  DevicePortError(DevicePortErrorCode code, const std::string &message)
      : std::runtime_error(message), code_(code) {}

  [[nodiscard]] DevicePortErrorCode code() const noexcept { return code_; }

private:
  DevicePortErrorCode code_;
};

/** Adapter-private storage identity behind a view. The adapter authenticates
 * its own storage before any use; the optimizer never sees an address. */
class ViewStorage {
public:
  ViewStorage() = default;
  virtual ~ViewStorage() = default;
  ViewStorage(const ViewStorage &) = delete;
  ViewStorage &operator=(const ViewStorage &) = delete;
  ViewStorage(ViewStorage &&) = delete;
  ViewStorage &operator=(ViewStorage &&) = delete;
};

/** Exact element type and count of one requested or produced view. */
struct ViewShape final {
  StorageElement element;
  std::uint64_t element_count;

  friend bool operator==(const ViewShape &, const ViewShape &) = default;
};

/** One immutable device view over adapter-owned storage. Copies share the
 * same storage identity; nothing in a view is writable through the port. */
class DeviceView final {
public:
  DeviceView(ViewShape shape, std::shared_ptr<const ViewStorage> storage)
      : shape_(shape), storage_(std::move(storage)) {
    if (storage_ == nullptr || shape_.element_count == 0U) {
      throw DevicePortError(DevicePortErrorCode::view_rejected,
                            "a device view needs storage and a nonzero extent");
    }
  }

  [[nodiscard]] const ViewShape &shape() const noexcept { return shape_; }
  [[nodiscard]] const ViewStorage &storage() const noexcept {
    return *storage_;
  }

private:
  ViewShape shape_;
  std::shared_ptr<const ViewStorage> storage_;
};

/** contract: OPT-STATE-001 block_layout.block_size and
 * codebook_payloads.entry_count_each; they fix the q8 signature extents. */
using ::kamerton::optimizer::representation::CohortIndexKind;
using ::kamerton::optimizer::representation::CohortLayout;
using ::kamerton::optimizer::representation::q8_block_element_count;
using ::kamerton::optimizer::representation::q8_codebook_entry_count;

/** Closed, statically named engine-owned optimizer programs. */
enum class ProgramIdentity : std::uint8_t {
  advance_cohort_products,
  update_binary32_moment_parameter,
  update_hybrid_q8_parameter,
  reset_cohort_products,
  reset_binary32_moment_parameter,
  reset_hybrid_q8_parameter,
};

/** The scalar value record: materialized binary32 configuration values plus
 * one parameter's decay role and cohort layout. */
struct ProgramScalars final {
  float learning_rate;
  float beta_one;
  float beta_two;
  float optimizer_epsilon;
  float weight_decay;
  bool decays;
  CohortLayout cohort_layout;
};

/**
 * Declared typed signatures (inputs, then outputs, in this exact order; C is
 * the cohort count, N the parameter element count, B = ceil(N / 256)):
 * - advance_cohort_products: first and second beta products (binary32 C),
 *   frozen mask (unsigned8 C) -> next first and second products (binary32 C).
 * - update_binary32_moment_parameter: parameter, gradient, first and second
 *   moments (binary32 N), next first and second products (binary32 C), frozen
 *   mask (unsigned8 C) -> parameter, first and second moments (binary32 N).
 * - update_hybrid_q8_parameter: parameter, gradient (binary32 N), first code
 *   (unsigned8 N), first scale (binary32 B), second code (unsigned8 N), second
 *   scale (binary32 B), next first and second products (binary32 C), frozen
 *   mask (unsigned8 C), signed and unsigned codebooks (binary32 256) ->
 *   parameter (binary32 N), first code (unsigned8 N), first scale (binary32
 *   B), second code (unsigned8 N), second scale (binary32 B).
 * - reset_cohort_products: first and second products (binary32 C), selected
 *   mask (unsigned8 C) -> first and second products (binary32 C).
 * - reset_binary32_moment_parameter: parameter, authenticated material,
 *   first and second moments (binary32 N), selected mask (unsigned8 N) ->
 *   parameter, first and second moments (binary32 N).
 * - reset_hybrid_q8_parameter: parameter, authenticated material (binary32 N),
 *   first code (unsigned8 N), first scale (binary32 B), second code (unsigned8
 *   N), second scale (binary32 B), selected mask (unsigned8 N), signed and
 *   unsigned codebooks (binary32 256) -> the same outputs as q8 update.
 */
struct ProgramRequest final {
  ProgramIdentity program;
  std::vector<DeviceView> inputs;
  ProgramScalars scalars;
  std::vector<ViewShape> outputs;
};

/** Finite-status bits of a completed program (zero means clean). */
inline constexpr std::uint32_t gradient_nonfinite_status = 1U;
inline constexpr std::uint32_t result_nonfinite_status = 2U;
inline constexpr std::uint32_t cohort_address_status = 4U;

/** A complete fresh candidate view set plus its completed status. */
struct ProgramReceipt final {
  std::vector<DeviceView> outputs;
  std::uint32_t status;
};

/** Why an explicit host transfer of a state view happens. */
enum class TransferPurpose : std::uint8_t {
  checkpoint_publication,
  diagnostic,
};

/** The four ARCH-001 internal operations. Every call completes (and reports
 * failure by DevicePortError) before it returns; no uninitialized view and no
 * partial output ever leaves a failed call. */
class OptimizerDevicePort {
public:
  virtual ~OptimizerDevicePort() = default;

  /** One fresh view whose every element holds the exact fill bits. */
  [[nodiscard]] virtual DeviceView
  materialize_fresh_uniform_view(const ViewShape &shape,
                                 std::uint32_t fill_bits) = 0;
  /** One fresh view holding an authenticated host payload: the explicit
   * checkpoint/state-admission boundary, never a per-step fallback. */
  [[nodiscard]] virtual DeviceView
  upload_authenticated_state_view(const ViewShape &shape,
                                  std::span<const std::byte> payload) = 0;
  /** Runs one statically declared program over immutable inputs into fresh
   * outputs that never alias live state. */
  [[nodiscard]] virtual ProgramReceipt
  execute_optimizer_program(const ProgramRequest &request) = 0;
  /** Exact host bytes of one view for a declared purpose; live ownership is
   * unchanged. */
  [[nodiscard]] virtual std::vector<std::byte>
  download_explicit_state_view(const DeviceView &view,
                               TransferPurpose purpose) = 0;

  /** Begins batching finite status checks across multiple programs in one step.
   */
  virtual void begin_status_batch() {}
  /** Completes the batched status check, synchronizes, and returns accumulated
   * status. */
  virtual std::uint32_t finish_status_batch() { return 0U; }
  /** Aborts a pending status batch and synchronizes any in-flight execution. */
  virtual void abort_status_batch() noexcept {}

protected:
  OptimizerDevicePort() = default;
  OptimizerDevicePort(const OptimizerDevicePort &) = default;
  OptimizerDevicePort &operator=(const OptimizerDevicePort &) = default;
  OptimizerDevicePort(OptimizerDevicePort &&) = default;
  OptimizerDevicePort &operator=(OptimizerDevicePort &&) = default;
};

} // namespace kamerton::hip::optimizer::device_port
