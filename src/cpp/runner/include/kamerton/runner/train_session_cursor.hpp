#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "kamerton/configuration/configuration.hpp"
#include "kamerton/contracts/protocol/json.hpp"
#include "kamerton/contracts/protocol/request.hpp"
#include "kamerton/contracts/protocol/train_sequence.hpp"
#include "kamerton/runner/runner_error.hpp"
#include "kamerton/runner/train_provenance.hpp"

namespace kamerton::runner {

/** Closed ordinary train invocation context for request admission. */
enum class TrainInvocationMode : std::uint8_t {
  one_shot,
  session,
};

/** Refuse `train_sequence_control` outside ordinary train sessions. */
void require_train_sequence_control_session(TrainInvocationMode mode);

/** Validate cyclic pair grammar and `train_sequence_control` metadata once,
 * returning the distinct pair count K or throwing RunnerError. */
[[nodiscard]] std::uint32_t
admit_train_sequence_pairs(const contracts::protocol::RunnerRequest &request);

namespace detail {
[[nodiscard]] std::uint32_t
admit_cyclic_train_step_count(std::uint32_t pair_count,
                              std::span<const std::byte> control_bytes);
} // namespace detail

/** Authenticated cyclic train schedule produced only by validating the
 * request's distinct K pairs first and control step_count L once. */
class AdmittedCyclicSchedule final {
public:
  [[nodiscard]] constexpr std::uint32_t pair_count() const noexcept {
    return pair_count_;
  }
  [[nodiscard]] constexpr std::uint32_t step_limit() const noexcept {
    return step_limit_;
  }

private:
  struct Bounds final {
    std::uint32_t pair_count;
    std::uint32_t step_limit;
  };

  template <typename LoadControl>
  friend AdmittedCyclicSchedule
  admit_cyclic_train_schedule(const contracts::protocol::RunnerRequest &request,
                              LoadControl &&load_control);

  constexpr explicit AdmittedCyclicSchedule(Bounds bounds) noexcept
      : pair_count_(bounds.pair_count), step_limit_(bounds.step_limit) {}

  std::uint32_t pair_count_;
  std::uint32_t step_limit_;
};

/** Validate the request's distinct K pairs BEFORE loading control bytes, then
 * validate `train_sequence_control` JSON against K once (single parse of the
 * pair inventory). `load_control` receives the validated control reference and
 * returns an object exposing `.bytes()`. */
template <typename LoadControl>
[[nodiscard]] AdmittedCyclicSchedule
admit_cyclic_train_schedule(const contracts::protocol::RunnerRequest &request,
                            LoadControl &&load_control) {
  const auto pair_count = admit_train_sequence_pairs(request);
  const auto control_ref = std::ranges::find(
      request.inputs(), contracts::protocol::train_sequence_control_role,
      &contracts::protocol::ArtifactReference::name);
  const auto control = std::forward<LoadControl>(load_control)(*control_ref);
  const auto step_limit =
      detail::admit_cyclic_train_step_count(pair_count, control.bytes());
  return AdmittedCyclicSchedule(
      {.pair_count = pair_count, .step_limit = step_limit});
}

/** Single closed schedule representation distinguishing one-shot, fixed-horizon
 * session, and cyclic session training across shared runner, HIP, and Kokkos.
 */
class TrainSchedule final {
public:
  [[nodiscard]] static constexpr TrainSchedule one_shot() noexcept {
    return TrainSchedule(OneShot{});
  }

  [[nodiscard]] static constexpr TrainSchedule fixed_session() noexcept {
    return TrainSchedule(FixedSession{});
  }

  [[nodiscard]] static constexpr TrainSchedule
  cyclic_session(AdmittedCyclicSchedule admitted) noexcept {
    return TrainSchedule(admitted);
  }

  [[nodiscard]] constexpr bool is_session() const noexcept {
    return !std::holds_alternative<OneShot>(storage_);
  }

  [[nodiscard]] constexpr bool is_cyclic() const noexcept {
    return std::holds_alternative<AdmittedCyclicSchedule>(storage_);
  }

  [[nodiscard]] constexpr TrainInvocationMode invocation_mode() const noexcept {
    return is_session() ? TrainInvocationMode::session
                        : TrainInvocationMode::one_shot;
  }

  [[nodiscard]] constexpr const AdmittedCyclicSchedule &
  cyclic_schedule() const {
    return std::get<AdmittedCyclicSchedule>(storage_);
  }

private:
  struct OneShot final {};
  struct FixedSession final {};

  constexpr explicit TrainSchedule(OneShot tag) noexcept : storage_(tag) {}
  constexpr explicit TrainSchedule(FixedSession tag) noexcept : storage_(tag) {}
  constexpr explicit TrainSchedule(AdmittedCyclicSchedule admitted) noexcept
      : storage_(admitted) {}

  std::variant<OneShot, FixedSession, AdmittedCyclicSchedule> storage_;
};

/** Inputs for the pre-load cyclic K-pair host materialization byte sum. */
struct CyclicTrainByteInputs final {
  std::uint32_t pair_count = 0U;
  std::uint64_t base_host_bytes = 0U;
};

/** Compute the pre-load lower-bound host byte footprint of a cyclic train
 * request (base state + K declared raw pair files + K decoded pairs). Throws
 * TensorPackFormatError on invalid decimal counts or unsigned 64-bit overflow.
 */
[[nodiscard]] std::uint64_t cyclic_train_input_byte_sum(
    const contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    CyclicTrainByteInputs inputs);

/** Refuse a cyclic train request before file I/O when its pre-load byte sum
 * overflows or exceeds `maximum_bytes`. */
void require_cyclic_train_byte_bound(
    const contracts::protocol::RunnerRequest &request,
    const configuration::AdmittedConfiguration &configuration,
    CyclicTrainByteInputs inputs, std::uint64_t maximum_bytes);

struct TrainSessionCursorConfig final {
  std::uint32_t pair_count;
  std::uint32_t step_limit;
  std::uint64_t initial_update_count;
};

struct TrainCursorScheduleInputs final {
  std::uint32_t fixed_step_count;
  std::uint64_t initial_update_count;
};

struct CyclicStepCompletion final {
  std::size_t pair_index;
  std::string_view incoming_generation;
  std::string_view outgoing_generation;
};

struct CyclicFinalPairQuery final {
  std::uint64_t completed;
  std::uint32_t pair_count;
};

/** Shared-family ordinary training session cursor for both fixed-horizon and
 * cyclic train sessions: validates K, L, and UINT64 update-count headroom,
 * resolves step pair indices, enforces one unified RUN/retirement and FINISH
 * lifecycle across HIP and Kokkos, verifies final update_count ==
 * before + completed, and builds the final cyclic provenance record. */
class TrainSessionCursor final {
public:
  explicit TrainSessionCursor(TrainSessionCursorConfig config)
      : pair_count_(config.pair_count), step_limit_(config.step_limit),
        initial_update_count_(config.initial_update_count) {
    if (pair_count_ == 0U ||
        pair_count_ > contracts::protocol::maximum_train_sequence_pairs) {
      throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                        contracts::protocol::train_sequence_pair_bounds_error);
    }
    if (step_limit_ < pair_count_ ||
        step_limit_ > contracts::protocol::maximum_train_session_work) {
      throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                        contracts::protocol::train_sequence_step_bounds_error);
    }
    validate_update_headroom();
  }

  [[nodiscard]] static TrainSessionCursor
  for_schedule(TrainSchedule schedule, TrainCursorScheduleInputs inputs) {
    if (schedule.is_cyclic()) {
      const auto &cyclic = schedule.cyclic_schedule();
      return TrainSessionCursor({
          .pair_count = cyclic.pair_count(),
          .step_limit = cyclic.step_limit(),
          .initial_update_count = inputs.initial_update_count,
      });
    }
    return TrainSessionCursor(inputs);
  }

  [[nodiscard]] bool is_cyclic() const noexcept { return cyclic_; }
  [[nodiscard]] std::uint32_t pair_count() const noexcept {
    return pair_count_;
  }
  [[nodiscard]] std::uint32_t step_limit() const noexcept {
    return step_limit_;
  }

  /** Validate RUN bounds without retiring valid pending work; only execution
   * failures (`retire()`) or publication (`mark_finished()`) retire the
   * cursor, matching both HIP and Kokkos identically. */
  void require_run_count(std::uint32_t count) const {
    if (terminal_ || count == 0U || count > remaining()) {
      throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                        "train requires a live nonempty remaining prefix");
    }
  }

  [[nodiscard]] std::uint64_t completed() const noexcept { return completed_; }
  [[nodiscard]] std::uint64_t remaining() const noexcept {
    return static_cast<std::uint64_t>(step_limit_) - completed_;
  }

  void retire() noexcept { terminal_ = true; }

  [[nodiscard]] std::size_t next_pair_index() const noexcept {
    return cyclic_ ? static_cast<std::size_t>(completed_ % pair_count_)
                   : static_cast<std::size_t>(completed_);
  }

  void record_completed_step(CyclicStepCompletion step) {
    if (completed_ >= step_limit_ || step.pair_index != next_pair_index()) {
      throw std::logic_error(
          "cyclic train cursor received an out-of-order or overflowing step");
    }
    last_pair_index_ = step.pair_index;
    last_incoming_generation_.assign(step.incoming_generation);
    last_outgoing_generation_.assign(step.outgoing_generation);
    ++completed_;
  }

  void advance_fixed_steps(std::uint32_t count) {
    if (cyclic_ || count > remaining()) {
      throw std::logic_error(
          "fixed-horizon train cursor received invalid step count");
    }
    completed_ += count;
  }

  void require_finishable() const {
    if (cyclic_) {
      if (terminal_ || completed_ == 0U || completed_ > step_limit_) {
        throw RunnerError(
            RunnerErrorCode::invalid_operation_shape,
            "train publication requires a valid live completed prefix");
      }
      return;
    }
    if (terminal_ || completed_ != step_limit_) {
      throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                        "train publication requires its complete live prefix");
    }
  }

  void verify_final_update_count(std::uint64_t final_update_count) const {
    if (final_update_count != initial_update_count_ + completed_) {
      throw std::logic_error("train update count must advance once per step");
    }
  }

  void mark_finished() noexcept { terminal_ = true; }

  [[nodiscard]] std::size_t final_pair_index() const {
    require_finishable();
    return last_pair_index_;
  }

  template <typename StepLookup, typename ReferenceLookup>
  [[nodiscard]] contracts::protocol::detail::JsonValue
  make_final_step_record(float loss, const StepLookup &step_at,
                         const ReferenceLookup &reference_for) const {
    require_finishable();
    const auto &step = step_at(last_pair_index_);
    return make_train_step_record({
        .step_ordinal = step.ordinal,
        .input = reference_for(step.input_role),
        .target = reference_for(step.target_role),
        .loss = loss,
        .incoming_generation = last_incoming_generation_,
        .outgoing_generation = last_outgoing_generation_,
    });
  }

  [[nodiscard]] static constexpr std::size_t
  final_pair_index_for(CyclicFinalPairQuery query) noexcept {
    return static_cast<std::size_t>((query.completed - 1U) % query.pair_count);
  }

private:
  explicit TrainSessionCursor(TrainCursorScheduleInputs inputs)
      : cyclic_(false), pair_count_(inputs.fixed_step_count),
        step_limit_(inputs.fixed_step_count),
        initial_update_count_(inputs.initial_update_count) {
    validate_update_headroom();
  }

  void validate_update_headroom() const {
    if (step_limit_ >
        std::numeric_limits<std::uint64_t>::max() - initial_update_count_) {
      throw RunnerError(RunnerErrorCode::invalid_operation_shape,
                        "train step limit overflows UINT64 update count");
    }
  }

  bool cyclic_ = true;
  bool terminal_ = false;
  std::uint32_t pair_count_ = 0U;
  std::uint32_t step_limit_ = 0U;
  std::uint64_t initial_update_count_ = 0U;
  std::uint64_t completed_ = 0U;
  std::size_t last_pair_index_ = 0U;
  std::string last_incoming_generation_;
  std::string last_outgoing_generation_;
};

/** Non-swappable fixed-horizon step slice handed to engine backends. */
struct FixedStepRange final {
  std::uint64_t offset;
  std::uint32_t count;
};

/** Shared ordinary/session prepared train owner: enforces one RUN/retirement
 * and one non-virtual FINISH (guard -> publish -> verify -> mark) lifecycle
 * over TrainSessionCursor across HIP and Kokkos; each engine supplies only its
 * device step execution, single scalar loss download, and publication hook. */
template <typename Result> class PreparedTrainOwner {
public:
  virtual ~PreparedTrainOwner() = default;
  PreparedTrainOwner(const PreparedTrainOwner &) = delete;
  PreparedTrainOwner &operator=(const PreparedTrainOwner &) = delete;
  PreparedTrainOwner(PreparedTrainOwner &&) = delete;
  PreparedTrainOwner &operator=(PreparedTrainOwner &&) = delete;

  [[nodiscard]] std::uint64_t run(std::uint32_t count) {
    auto &state_cursor = cursor();
    state_cursor.require_run_count(count);
    try {
      if (state_cursor.is_cyclic()) {
        run_cyclic_steps(count);
      } else {
        run_fixed_steps({.offset = state_cursor.completed(), .count = count});
        state_cursor.advance_fixed_steps(count);
      }
      return state_cursor.completed();
    } catch (...) {
      state_cursor.retire();
      throw;
    }
  }

  [[nodiscard]] Result finish() {
    auto &state_cursor = cursor();
    state_cursor.require_finishable();
    try {
      auto published = finish_and_publish();
      state_cursor.verify_final_update_count(published.final_update_count);
      state_cursor.mark_finished();
      return std::move(published.result);
    } catch (...) {
      state_cursor.retire();
      throw;
    }
  }

  [[nodiscard]] Result finish_all() {
    static_cast<void>(run(work_limit()));
    return finish();
  }

  [[nodiscard]] std::uint32_t work_limit() const noexcept {
    return cursor().step_limit();
  }

protected:
  struct FinishedTrainResult final {
    Result result;
    std::uint64_t final_update_count = 0U;
  };

  PreparedTrainOwner() = default;
  [[nodiscard]] virtual TrainSessionCursor &cursor() noexcept = 0;
  [[nodiscard]] virtual const TrainSessionCursor &cursor() const noexcept = 0;
  virtual void run_fixed_steps(FixedStepRange range) = 0;
  virtual void run_cyclic_steps(std::uint32_t count) = 0;
  [[nodiscard]] virtual FinishedTrainResult finish_and_publish() = 0;
};

} // namespace kamerton::runner
