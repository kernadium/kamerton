#include "optimizer_device_port.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../hip_device/hip_device_resources.hpp"
#include "optimizer_device_port_internal.hpp"
#include "optimizer_device_program_dispatch.hpp"

namespace kamerton::hip::backend {

struct HipOptimizerDevicePort::HipBufferPool final {
  std::unordered_map<std::size_t, std::vector<detail::DeviceBuffer<std::byte>>>
      free_by_bytes;
  std::optional<detail::DeviceBuffer<std::uint32_t>> status_buffer;
  std::optional<detail::DeviceBuffer<std::uint32_t>> unbatched_status_buffer;

  [[nodiscard]] detail::DeviceBuffer<std::byte> acquire(std::size_t bytes) {
    auto &free_list = free_by_bytes[bytes];
    if (!free_list.empty()) {
      auto buffer = std::move(free_list.back());
      free_list.pop_back();
      return buffer;
    }
    return detail::DeviceBuffer<std::byte>(bytes);
  }
};

namespace {

[[nodiscard]] std::atomic<std::uint64_t> &completed_process_programs() {
  static std::atomic<std::uint64_t> completed{0U};
  return completed;
}

/** Adapter-owned or borrowed device storage bound to one port. Only owned
 * storage is ever writable, and only before its view is returned. */
class HipViewStorage final : public port::ViewStorage {
public:
  HipViewStorage(const HipOptimizerDevicePort *anchor, std::size_t byte_count,
                 detail::DeviceBuffer<std::byte> buffer,
                 std::weak_ptr<HipOptimizerDevicePort::HipBufferPool> pool)
      : anchor_(anchor), byte_count_(byte_count), owned_(std::move(buffer)),
        readable_(owned_->data()), pool_(std::move(pool)) {}

  HipViewStorage(const HipOptimizerDevicePort *anchor, const void *borrowed,
                 std::shared_ptr<const void> owner)
      : anchor_(anchor), readable_(borrowed), owner_(std::move(owner)) {}

  HipViewStorage(const HipViewStorage &) = delete;
  HipViewStorage &operator=(const HipViewStorage &) = delete;
  HipViewStorage(HipViewStorage &&) = delete;
  HipViewStorage &operator=(HipViewStorage &&) = delete;

  ~HipViewStorage() override {
    if (owned_.has_value()) {
      if (const auto pool = pool_.lock()) {
        try {
          pool->free_by_bytes[byte_count_].push_back(std::move(*owned_));
        } catch (const std::exception &error) {
          static_cast<void>(error);
        }
      }
    }
  }

  [[nodiscard]] const HipOptimizerDevicePort *anchor() const noexcept {
    return anchor_;
  }
  [[nodiscard]] const void *readable() const noexcept { return readable_; }
  /** The fresh storage a program or fill writes; null when borrowed. */
  [[nodiscard]] void *writable() const noexcept {
    return owned_.has_value() ? static_cast<void *>(owned_->data()) : nullptr;
  }

private:
  const HipOptimizerDevicePort *anchor_;
  std::size_t byte_count_ = 0U;
  mutable std::optional<detail::DeviceBuffer<std::byte>> owned_;
  const void *readable_ = nullptr;
  std::weak_ptr<HipOptimizerDevicePort::HipBufferPool> pool_;
  std::shared_ptr<const void> owner_;
};

[[nodiscard]] std::size_t byte_extent(const port::ViewShape &shape) {
  const std::uint64_t width = port::element_byte_count(shape.element);
  if (shape.element_count == 0U ||
      shape.element_count > std::numeric_limits<std::size_t>::max() / width) {
    throw DevicePortError(DevicePortErrorCode::extent_unrepresentable,
                          "device view extent is unrepresentable");
  }
  return static_cast<std::size_t>(shape.element_count * width);
}

void require_transfer(hipError_t status, std::string_view operation) {
  if (status != hipSuccess) {
    throw DevicePortError(DevicePortErrorCode::transfer_failed,
                          std::string(operation) + ": " +
                              hipGetErrorString(status));
  }
}

void require_completion(hipError_t status) {
  if (status != hipSuccess) {
    throw DevicePortError(DevicePortErrorCode::completion_failed,
                          std::string("optimizer device completion: ") +
                              hipGetErrorString(status));
  }
  ++detail::graph_transfer_ledger().stream_completions;
}

[[nodiscard]] DevicePortErrorCode code_for(DevicePortFailureStage stage) {
  switch (stage) {
  case DevicePortFailureStage::allocation:
    return DevicePortErrorCode::allocation_failed;
  case DevicePortFailureStage::upload:
    return DevicePortErrorCode::transfer_failed;
  case DevicePortFailureStage::launch:
    return DevicePortErrorCode::launch_failed;
  case DevicePortFailureStage::nonfinite_status:
  case DevicePortFailureStage::completion:
  case DevicePortFailureStage::payload_round_trip:
  case DevicePortFailureStage::graph_payload_round_trip:
    return DevicePortErrorCode::completion_failed;
  }
  return DevicePortErrorCode::completion_failed;
}

} // namespace

HipOptimizerDevicePort::HipOptimizerDevicePort(detail::DeviceContext &context)
    : context_(context), buffer_pool_(std::make_shared<HipBufferPool>()) {}

HipOptimizerDevicePort::~HipOptimizerDevicePort() {
  if (!pending_parameter_copies_.empty()) {
    static_cast<void>(hipStreamSynchronize(context_.stream()));
  }
}

DeviceTransferLedger
HipOptimizerDevicePort::thread_graph_transfer_ledger() noexcept {
  return detail::graph_transfer_ledger();
}

std::uint64_t HipOptimizerDevicePort::process_program_executions() noexcept {
  return completed_process_programs().load();
}

void HipOptimizerDevicePort::inject_failure(DevicePortFailureStage stage,
                                            std::uint32_t skip) {
  armed_failure_ = ArmedFailure{.stage = stage, .remaining_skips = skip};
}

bool HipOptimizerDevicePort::fires(DevicePortFailureStage stage) {
  if (!armed_failure_.has_value() || armed_failure_->stage != stage) {
    return false;
  }
  if (armed_failure_->remaining_skips > 0U) {
    --armed_failure_->remaining_skips;
    return false;
  }
  armed_failure_.reset();
  return true;
}

void HipOptimizerDevicePort::failure_point(DevicePortFailureStage stage) {
  if (fires(stage)) {
    throw DevicePortError(code_for(stage),
                          "injected optimizer device port failure");
  }
}

void HipOptimizerDevicePort::record(DeviceTransferKind kind,
                                    std::uint64_t byte_count) {
  const auto index = std::to_underlying(kind);
  ++ledger_.transfer_count.at(index);
  ledger_.byte_count.at(index) += byte_count;
}

namespace {

[[nodiscard]] const HipViewStorage &
authenticated(const HipOptimizerDevicePort *anchor,
              const port::DeviceView &view, StorageElement element) {
  const auto *storage = dynamic_cast<const HipViewStorage *>(&view.storage());
  if (storage == nullptr || storage->anchor() != anchor ||
      view.shape().element != element) {
    throw DevicePortError(DevicePortErrorCode::view_rejected,
                          "device view is foreign to this optimizer port");
  }
  return *storage;
}

} // namespace

const void *HipOptimizerDevicePort::readable(const port::DeviceView &view,
                                             StorageElement element) const {
  return authenticated(this, view, element).readable();
}

void HipOptimizerDevicePort::copy_binary32_to(
    const port::DeviceView &source, detail::DeviceBuffer<float> &destination) {
  const void *values = readable(source, StorageElement::binary32);
  if (source.shape().element_count != destination.size()) {
    throw DevicePortError(DevicePortErrorCode::view_rejected,
                          "resident graph parameter extent differs");
  }
  pending_parameter_copies_.push_back(source);
  require_transfer(hipMemcpyAsync(destination.data(), values,
                                  destination.size() * sizeof(float),
                                  hipMemcpyDeviceToDevice, context_.stream()),
                   "resident graph parameter copy");
  if (fires(DevicePortFailureStage::graph_payload_round_trip)) {
    complete_parameter_copies();
    std::vector<float> round_trip_values(destination.size());
    destination.download(round_trip_values, context_.stream());
    require_completion(hipStreamSynchronize(context_.stream()));
    destination.upload(round_trip_values, context_.stream());
    require_completion(hipStreamSynchronize(context_.stream()));
  }
}

void HipOptimizerDevicePort::complete_parameter_copies() {
  if (!pending_parameter_copies_.empty()) {
    require_completion(hipStreamSynchronize(context_.stream()));
    pending_parameter_copies_.clear();
  }
}

void *HipOptimizerDevicePort::writable(const port::DeviceView &view,
                                       StorageElement element) const {
  void *destination = authenticated(this, view, element).writable();
  if (destination == nullptr) {
    throw DevicePortError(DevicePortErrorCode::view_rejected,
                          "a borrowed device view is never written");
  }
  return destination;
}

port::DeviceView
HipOptimizerDevicePort::allocate(const port::ViewShape &shape) {
  const std::size_t bytes = byte_extent(shape);
  failure_point(DevicePortFailureStage::allocation);
  try {
    return {shape,
            std::make_shared<const HipViewStorage>(
                this, bytes, buffer_pool_->acquire(bytes), buffer_pool_)};
  } catch (const DeviceBackendError &error) {
    throw DevicePortError(DevicePortErrorCode::allocation_failed, error.what());
  }
}

port::DeviceView HipOptimizerDevicePort::materialize_fresh_uniform_view(
    const port::ViewShape &shape, std::uint32_t fill_bits) {
  auto view = allocate(shape);
  void *destination = writable(view, shape.element);
  const auto count = static_cast<std::size_t>(shape.element_count);
  if (shape.element == StorageElement::binary32) {
    require_transfer(hipMemsetD32Async(destination,
                                       std::bit_cast<int>(fill_bits), count,
                                       context_.stream()),
                     "optimizer uniform binary32 fill");
  } else {
    if (fill_bits > std::numeric_limits<std::uint8_t>::max()) {
      throw DevicePortError(DevicePortErrorCode::signature_mismatch,
                            "an unsigned8 fill pattern exceeds one byte");
    }
    require_transfer(hipMemsetD8Async(destination,
                                      static_cast<unsigned char>(fill_bits),
                                      count, context_.stream()),
                     "optimizer uniform unsigned8 fill");
  }
  failure_point(DevicePortFailureStage::completion);
  require_completion(hipStreamSynchronize(context_.stream()));
  return view;
}

port::DeviceView HipOptimizerDevicePort::upload_authenticated_state_view(
    const port::ViewShape &shape, std::span<const std::byte> payload) {
  const std::size_t bytes = byte_extent(shape);
  if (payload.size() != bytes) {
    throw DevicePortError(DevicePortErrorCode::signature_mismatch,
                          "state payload extent differs from its view shape");
  }
  auto view = allocate(shape);
  failure_point(DevicePortFailureStage::upload);
  require_transfer(hipMemcpyAsync(writable(view, shape.element), payload.data(),
                                  bytes, hipMemcpyHostToDevice,
                                  context_.stream()),
                   "optimizer state admission upload");
  failure_point(DevicePortFailureStage::completion);
  require_completion(hipStreamSynchronize(context_.stream()));
  record(DeviceTransferKind::state_admission_upload, bytes);
  return view;
}

std::vector<std::byte> HipOptimizerDevicePort::download_explicit_state_view(
    const port::DeviceView &view, port::TransferPurpose purpose) {
  const void *source = readable(view, view.shape().element);
  const std::size_t bytes = byte_extent(view.shape());
  std::vector<std::byte> result(bytes);
  require_transfer(hipMemcpyAsync(result.data(), source, bytes,
                                  hipMemcpyDeviceToHost, context_.stream()),
                   "optimizer explicit state download");
  require_completion(hipStreamSynchronize(context_.stream()));
  record(purpose == port::TransferPurpose::checkpoint_publication
             ? DeviceTransferKind::checkpoint_publication_download
             : DeviceTransferKind::diagnostic_download,
         bytes);
  return result;
}

void HipOptimizerDevicePort::begin_status_batch() {
  if (status_batch_active_) {
    return;
  }
  if (!buffer_pool_->status_buffer.has_value()) {
    try {
      buffer_pool_->status_buffer.emplace(1U);
    } catch (const DeviceBackendError &error) {
      throw DevicePortError(DevicePortErrorCode::allocation_failed,
                            error.what());
    }
  }
  require_transfer(hipMemsetD32Async(buffer_pool_->status_buffer->data(), 0, 1U,
                                     context_.stream()),
                   "optimizer batched status reset");
  status_batch_active_ = true;
  batched_injected_status_ = 0U;
}

std::uint32_t HipOptimizerDevicePort::finish_status_batch() {
  if (!status_batch_active_ || !buffer_pool_->status_buffer.has_value()) {
    return 0U;
  }
  status_batch_active_ = false;
  failure_point(DevicePortFailureStage::completion);
  std::array<std::uint32_t, 1U> completed{};
  hipStream_t stream = context_.stream();
  require_transfer(
      hipMemcpyAsync(completed.data(), buffer_pool_->status_buffer->data(),
                     sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream),
      "optimizer batched status download");
  require_completion(hipStreamSynchronize(stream));
  record(DeviceTransferKind::program_status_download, sizeof(std::uint32_t));
  std::uint32_t finite_status = completed.front() | batched_injected_status_;
  batched_injected_status_ = 0U;
  if (fires(DevicePortFailureStage::nonfinite_status)) {
    finite_status |= port::result_nonfinite_status;
  }
  return finite_status;
}

void HipOptimizerDevicePort::abort_status_batch() noexcept {
  if (status_batch_active_) {
    status_batch_active_ = false;
    static_cast<void>(hipStreamSynchronize(context_.stream()));
  }
  batched_injected_status_ = 0U;
}

port::DeviceView
HipOptimizerDevicePort::borrow_binary32(const float *values,
                                        std::uint64_t element_count,
                                        std::shared_ptr<const void> owner) {
  if (values == nullptr) {
    throw DevicePortError(DevicePortErrorCode::view_rejected,
                          "a borrowed device view needs storage");
  }
  // The port never writes an input view; borrowed storage stays immutable.
  return {{.element = StorageElement::binary32, .element_count = element_count},
          std::make_shared<const HipViewStorage>(
              this, static_cast<const void *>(values), std::move(owner))};
}

std::uint32_t *HipOptimizerDevicePort::prepare_program_status() {
  failure_point(DevicePortFailureStage::allocation);
  if (status_batch_active_ && buffer_pool_->status_buffer.has_value()) {
    return buffer_pool_->status_buffer->data();
  }
  try {
    if (!buffer_pool_->unbatched_status_buffer.has_value()) {
      buffer_pool_->unbatched_status_buffer.emplace(1U);
    }
  } catch (const DeviceBackendError &error) {
    throw DevicePortError(DevicePortErrorCode::allocation_failed, error.what());
  }
  require_transfer(
      hipMemsetD32Async(buffer_pool_->unbatched_status_buffer->data(), 0, 1U,
                        context_.stream()),
      "optimizer program status reset");
  return buffer_pool_->unbatched_status_buffer->data();
}

std::uint32_t
HipOptimizerDevicePort::complete_program_status(std::uint32_t *status_data) {
  if (status_batch_active_) {
    if (fires(DevicePortFailureStage::completion)) {
      throw DevicePortError(DevicePortErrorCode::completion_failed,
                            "injected optimizer device port failure");
    }
    if (fires(DevicePortFailureStage::nonfinite_status)) {
      batched_injected_status_ |= port::result_nonfinite_status;
    }
    return 0U;
  }
  failure_point(DevicePortFailureStage::completion);
  std::array<std::uint32_t, 1U> completed{};
  hipStream_t stream = context_.stream();
  require_transfer(hipMemcpyAsync(completed.data(), status_data,
                                  sizeof(std::uint32_t), hipMemcpyDeviceToHost,
                                  stream),
                   "optimizer program status download");
  require_completion(hipStreamSynchronize(stream));
  record(DeviceTransferKind::program_status_download, sizeof(std::uint32_t));
  std::uint32_t finite_status = completed.front();
  if (fires(DevicePortFailureStage::nonfinite_status)) {
    finite_status |= port::result_nonfinite_status;
  }
  return finite_status;
}

port::ProgramReceipt HipOptimizerDevicePort::execute_optimizer_program(
    const port::ProgramRequest &request) {
  if (fires(DevicePortFailureStage::payload_round_trip)) {
    // Physical OPTIMIZER_DEVICE_OFFLOAD negative: a real complete input
    // crosses host memory and returns before the unchanged program executes.
    const auto &source = request.inputs.at(0U);
    const auto bytes =
        download_explicit_state_view(source, port::TransferPurpose::diagnostic);
    static_cast<void>(upload_authenticated_state_view(source.shape(), bytes));
  }
  const auto outputs_shape = declared_outputs(request);
  if (request.outputs != outputs_shape) {
    throw DevicePortError(
        DevicePortErrorCode::signature_mismatch,
        "requested outputs differ from the declared signature");
  }
  const auto binary32 = [this, &request](std::size_t index) {
    return static_cast<const float *>(
        readable(request.inputs[index], StorageElement::binary32));
  };
  const auto unsigned8 = [this, &request](std::size_t index) {
    return static_cast<const std::uint8_t *>(
        readable(request.inputs[index], StorageElement::unsigned8));
  };
  std::vector<port::DeviceView> outputs;
  outputs.reserve(outputs_shape.size());
  for (const auto &shape : outputs_shape) {
    outputs.push_back(allocate(shape));
  }
  const auto binary32_output = [this, &outputs](std::size_t index) {
    return static_cast<float *>(
        writable(outputs[index], StorageElement::binary32));
  };
  const auto unsigned8_output = [this, &outputs](std::size_t index) {
    return static_cast<std::uint8_t *>(
        writable(outputs[index], StorageElement::unsigned8));
  };
  std::uint32_t *status_data = prepare_program_status();
  failure_point(DevicePortFailureStage::launch);
  hipStream_t stream = context_.stream();
  try {
    const OptimizerProgramDispatch dispatch{
        .binary32 = binary32,
        .unsigned8 = unsigned8,
        .binary32_output = binary32_output,
        .unsigned8_output = unsigned8_output,
        .element_count = outputs_shape.front().element_count,
        .status = status_data,
        .stream = stream,
    };
    dispatch.launch(request);
  } catch (const DeviceBackendError &error) {
    throw DevicePortError(DevicePortErrorCode::launch_failed, error.what());
  }
  const hipError_t launched = hipGetLastError();
  if (launched != hipSuccess) {
    throw DevicePortError(DevicePortErrorCode::launch_failed,
                          std::string("optimizer program launch: ") +
                              hipGetErrorString(launched));
  }
  const std::uint32_t finite_status = complete_program_status(status_data);
  ++program_executions_;
  completed_process_programs().fetch_add(1U);
  return {.outputs = std::move(outputs), .status = finite_status};
}

} // namespace kamerton::hip::backend
