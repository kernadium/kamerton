#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "../../optimizer/device/device_port.hpp"

namespace kamerton::hip::backend {
namespace detail {
class DeviceContext;
template <typename Element> class DeviceBuffer;
} // namespace detail

/** Host transfer classes the adapter meters for the ARCH-001
 * OPTIMIZER_DEVICE_OFFLOAD control. Only program status words are admitted
 * between state admission and an explicit publication or diagnostic. */
enum class DeviceTransferKind : std::uint8_t {
  state_admission_upload,
  checkpoint_publication_download,
  diagnostic_download,
  program_status_download,
};
inline constexpr std::size_t device_transfer_kind_count = 4U;

struct DeviceTransferLedger final {
  std::array<std::uint64_t, device_transfer_kind_count> transfer_count{};
  std::array<std::uint64_t, device_transfer_kind_count> byte_count{};
  std::uint64_t allocations{};
  std::uint64_t stream_completions{};
};

/** Adapter stages at which the ARCH-001 OPTIMIZER_DEVICE_EARLY_ADOPTION
 * control injects one failure. */
enum class DevicePortFailureStage : std::uint8_t {
  allocation,
  upload,
  launch,
  nonfinite_status,
  completion,
  payload_round_trip,
  graph_payload_round_trip,
};

/**
 * The cpp_hip HIP implementation of the optimizer device port (ARCH-001
 * backend_adapter role): authenticated buffer unwrapping, allocation, raw-bit
 * vendor fill and copy, invocation of the statically declared device-program
 * entry points and synchronization. It receives no state container, variant
 * selection, cohort algorithm, q8 policy or parameter-role selector; every
 * program request arrives already derived by the optimizer host.
 */
class HipOptimizerDevicePort final
    : public optimizer::device_port::OptimizerDevicePort {
public:
  explicit HipOptimizerDevicePort(detail::DeviceContext &context);
  ~HipOptimizerDevicePort() override;

  HipOptimizerDevicePort(const HipOptimizerDevicePort &) = delete;
  HipOptimizerDevicePort &operator=(const HipOptimizerDevicePort &) = delete;
  HipOptimizerDevicePort(HipOptimizerDevicePort &&) = delete;
  HipOptimizerDevicePort &operator=(HipOptimizerDevicePort &&) = delete;

  [[nodiscard]] optimizer::device_port::DeviceView
  materialize_fresh_uniform_view(const optimizer::device_port::ViewShape &shape,
                                 std::uint32_t fill_bits) override;
  [[nodiscard]] optimizer::device_port::DeviceView
  upload_authenticated_state_view(
      const optimizer::device_port::ViewShape &shape,
      std::span<const std::byte> payload) override;
  [[nodiscard]] optimizer::device_port::ProgramReceipt
  execute_optimizer_program(
      const optimizer::device_port::ProgramRequest &request) override;
  [[nodiscard]] std::vector<std::byte> download_explicit_state_view(
      const optimizer::device_port::DeviceView &view,
      optimizer::device_port::TransferPurpose purpose) override;

  void begin_status_batch() override;
  std::uint32_t finish_status_batch() override;
  void abort_status_batch() noexcept override;

  /** A borrowed binary32 view of live device storage on this port's device.
   * `owner` keeps that storage alive for as long as any copy of the view. */
  [[nodiscard]] optimizer::device_port::DeviceView
  borrow_binary32(const float *values, std::uint64_t element_count,
                  std::shared_ptr<const void> owner);

  /** Enqueues an authenticated parameter copy and retains its source until
   * complete_parameter_copies. No host payload is involved. */
  void copy_binary32_to(const optimizer::device_port::DeviceView &source,
                        detail::DeviceBuffer<float> &destination);
  void complete_parameter_copies();

  [[nodiscard]] const DeviceTransferLedger &transfer_ledger() const noexcept {
    return ledger_;
  }
  [[nodiscard]] std::uint64_t program_executions() const noexcept {
    return program_executions_;
  }
  /** Completed program executions of every port in this process. */
  [[nodiscard]] static std::uint64_t process_program_executions() noexcept;
  /** Actual DeviceBuffer host transfer boundaries on this calling thread,
   * including graph staging that does not use the optimizer port. */
  [[nodiscard]] static DeviceTransferLedger
  thread_graph_transfer_ledger() noexcept;

  /** Arms exactly one failure at the (skip + 1)-th next occurrence of
   * `stage`; a nonfinite_status failure marks the completed receipt instead of
   * throwing. */
  void inject_failure(DevicePortFailureStage stage, std::uint32_t skip = 0U);

  struct HipBufferPool;

private:
  struct ArmedFailure final {
    DevicePortFailureStage stage;
    std::uint32_t remaining_skips;
  };

  [[nodiscard]] bool fires(DevicePortFailureStage stage);
  void failure_point(DevicePortFailureStage stage);
  void record(DeviceTransferKind kind, std::uint64_t byte_count);
  [[nodiscard]] const void *
  readable(const optimizer::device_port::DeviceView &view,
           optimizer::device_port::StorageElement element) const;
  [[nodiscard]] void *
  writable(const optimizer::device_port::DeviceView &view,
           optimizer::device_port::StorageElement element) const;
  [[nodiscard]] optimizer::device_port::DeviceView
  allocate(const optimizer::device_port::ViewShape &shape);
  [[nodiscard]] std::uint32_t *prepare_program_status();
  [[nodiscard]] std::uint32_t
  complete_program_status(std::uint32_t *status_data);

  detail::DeviceContext &context_;
  DeviceTransferLedger ledger_;
  std::uint64_t program_executions_ = 0U;
  std::optional<ArmedFailure> armed_failure_;
  std::vector<optimizer::device_port::DeviceView> pending_parameter_copies_;
  std::shared_ptr<HipBufferPool> buffer_pool_;
  bool status_batch_active_ = false;
  std::uint32_t batched_injected_status_ = 0U;
};

} // namespace kamerton::hip::backend
