#include "cpu_roof_probe/measurements.hpp"

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <omp.h>
#include <pthread.h>
#include <sched.h>
#include <span>
#include <sys/mman.h>
#include <system_error>
#include <utility>
#include <vector>

#include "cpu_roof_probe/clock.hpp"
#include "cpu_roof_probe/errors.hpp"
#include "cpu_roof_probe/sha256.hpp"

namespace kamerton::cpu_roof_probe {
namespace {
// contract: deterministic byte witness, not work or a tolerance. Changing any
// of these constants changes the full-buffer witness and the verifier mirror.
inline constexpr unsigned int witness_multiplier = 131U;
inline constexpr unsigned int witness_increment = 17U;
inline constexpr unsigned int witness_byte_mask = 0xffU;

class MappedBuffer final {
public:
  explicit MappedBuffer(const std::uint64_t byte_count,
                        testing::MemoryAdvice advice = ::madvise)
      : byte_count_(byte_count) {
    if (byte_count > std::numeric_limits<std::size_t>::max()) {
      throw ProbeError("CPU bandwidth buffer exceeds process address range");
    }
    address_ =
        ::mmap(nullptr, static_cast<std::size_t>(byte_count),
               PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (address_ == MAP_FAILED) {
      const std::error_code error(errno, std::generic_category());
      throw ProbeError("cannot allocate CPU bandwidth buffer: " +
                       error.message());
    }
    if (advice(address_, static_cast<std::size_t>(byte_count), MADV_HUGEPAGE) !=
        0) {
      const int advice_error = errno;
      static_cast<void>(
          ::munmap(address_, static_cast<std::size_t>(byte_count)));
      address_ = MAP_FAILED;
      throw ProbeError(
          "cannot apply requested huge-page advice: " +
          std::error_code(advice_error, std::generic_category()).message());
    }
  }

  ~MappedBuffer() {
    if (address_ != MAP_FAILED) {
      static_cast<void>(
          ::munmap(address_, static_cast<std::size_t>(byte_count_)));
    }
  }

  MappedBuffer(const MappedBuffer &) = delete;
  MappedBuffer &operator=(const MappedBuffer &) = delete;
  MappedBuffer(MappedBuffer &&) = delete;
  MappedBuffer &operator=(MappedBuffer &&) = delete;

  [[nodiscard]] std::byte *data() { return static_cast<std::byte *>(address_); }
  [[nodiscard]] const std::byte *data() const {
    return static_cast<const std::byte *>(address_);
  }
  [[nodiscard]] std::span<const std::byte> bytes() const {
    return {data(), static_cast<std::size_t>(byte_count_)};
  }

private:
  void *address_ = MAP_FAILED;
  std::uint64_t byte_count_;
};

template <typename Operation>
void visit_openmp_workers(const ProbeSettings &settings, Operation operation,
                          const char *failure_message) {
  std::atomic<bool> valid = true;
#pragma omp parallel num_threads(settings.thread_count) shared(valid)
  {
    const int thread_number = omp_get_thread_num();
    if (thread_number < 0 ||
        static_cast<std::size_t>(thread_number) >=
            settings.selected_cpus.size() ||
        !operation(
            settings.selected_cpus[static_cast<std::size_t>(thread_number)])) {
      valid.store(false, std::memory_order_relaxed);
    }
  }
  if (!valid.load(std::memory_order_relaxed)) {
    throw ProbeError(failure_message);
  }
}

void bind_openmp_workers(const ProbeSettings &settings) {
  visit_openmp_workers(
      settings,
      [](const std::uint32_t cpu) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cpu, &mask);
        return ::pthread_setaffinity_np(::pthread_self(), sizeof(mask),
                                        &mask) == 0;
      },
      "cannot bind every OpenMP copy worker to its selected CPU");
}

void verify_openmp_workers(const ProbeSettings &settings) {
  visit_openmp_workers(
      settings,
      [](const std::uint32_t expected_cpu) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        const int observed_cpu = ::sched_getcpu();
        return ::pthread_getaffinity_np(::pthread_self(), sizeof(mask),
                                        &mask) == 0 &&
               CPU_COUNT(&mask) == 1 && CPU_ISSET(expected_cpu, &mask) != 0 &&
               std::cmp_equal(observed_cpu, expected_cpu);
      },
      "OpenMP copy worker affinity changed during measurement");
}

// Keep parallel first-touch and the identical offset-derived witness pattern.
void write_buffer_pattern(const ProbeSettings &settings, MappedBuffer &target,
                          MappedBuffer *initial_destination,
                          const unsigned int xor_mask) {
  const std::int64_t byte_count =
      static_cast<std::int64_t>(settings.buffer_bytes);
#pragma omp parallel for schedule(static) num_threads(settings.thread_count)
  for (std::int64_t index = 0; index < byte_count; ++index) {
    const auto pattern =
        (static_cast<unsigned int>(index) * witness_multiplier) +
        witness_increment;
    target.data()[index] =
        static_cast<std::byte>((pattern & witness_byte_mask) ^ xor_mask);
    if (initial_destination != nullptr) {
      initial_destination->data()[index] = std::byte{0};
    }
  }
}

void initialize_buffers(const ProbeSettings &settings, MappedBuffer &source,
                        MappedBuffer &destination) {
  write_buffer_pattern(settings, source, &destination, 0U);
}

void poison_destination(const ProbeSettings &settings,
                        MappedBuffer &destination) {
  write_buffer_pattern(settings, destination, nullptr, witness_byte_mask);
}

void parallel_copy(const ProbeSettings &settings, const MappedBuffer &source,
                   MappedBuffer &destination) {
  std::atomic<bool> valid = true;
#pragma omp parallel num_threads(settings.thread_count) shared(valid)
  {
    const std::uint64_t thread =
        static_cast<std::uint64_t>(omp_get_thread_num());
    const std::uint64_t team =
        static_cast<std::uint64_t>(omp_get_num_threads());
    if (team != settings.thread_count) {
      valid.store(false, std::memory_order_relaxed);
    } else {
      const std::uint64_t begin = settings.buffer_bytes * thread / team;
      const std::uint64_t end = settings.buffer_bytes * (thread + 1) / team;
      std::memcpy(destination.data() + begin, source.data() + begin,
                  static_cast<std::size_t>(end - begin));
    }
  }
  if (!valid.load(std::memory_order_relaxed)) {
    throw ProbeError("OpenMP did not retain the requested copy worker count");
  }
}

[[nodiscard]] std::vector<std::uint8_t>
boundary_bytes(const MappedBuffer &buffer,
               const std::vector<std::uint64_t> &offsets) {
  std::vector<std::uint8_t> values;
  values.reserve(offsets.size());
  for (const std::uint64_t offset : offsets) {
    values.push_back(std::to_integer<std::uint8_t>(buffer.data()[offset]));
  }
  return values;
}

} // namespace

void testing::allocate_bandwidth_buffer(const std::uint64_t byte_count,
                                        const MemoryAdvice advice) {
  const MappedBuffer buffer(byte_count, advice);
}

BandwidthMeasurement measure_memory_bandwidth(const ProbeSettings &settings,
                                              const CpuIdentity &cpu_identity) {
  const std::uint64_t working_set = checked_product({2, settings.buffer_bytes});
  if (working_set < checked_product({
                        minimum_dram_working_set_to_llc_ratio,
                        cpu_identity.aggregate_last_level_cache_bytes,
                    })) {
    throw ProbeError(
        "DRAM roof working set must be at least four times aggregate LLC");
  }
  omp_set_dynamic(0);
  omp_set_num_threads(static_cast<int>(settings.thread_count));
  bind_openmp_workers(settings);
  MappedBuffer source(settings.buffer_bytes);
  MappedBuffer destination(settings.buffer_bytes);
  initialize_buffers(settings, source, destination);
  verify_openmp_workers(settings);
  const std::vector<std::uint64_t> offsets = {
      0,
      settings.buffer_bytes / 2,
      settings.buffer_bytes - 1,
  };
  const std::vector<std::uint8_t> expected_boundaries =
      boundary_bytes(source, offsets);
  std::vector<std::uint8_t> poison_bytes;
  poison_bytes.reserve(offsets.size());
  for (const std::uint8_t expected : expected_boundaries) {
    poison_bytes.push_back(
        static_cast<std::uint8_t>(expected ^ witness_byte_mask));
  }
  const std::string source_sha256 = sha256_bytes(source.bytes());
  for (std::uint32_t iteration = 0; iteration < settings.warmup_iterations;
       ++iteration) {
    poison_destination(settings, destination);
    parallel_copy(settings, source, destination);
    if (sha256_bytes(destination.bytes()) != source_sha256) {
      throw ProbeError(
          "parallel-copy warmup failed its fully poisoned buffer witness");
    }
  }
  std::vector<std::uint64_t> durations;
  std::vector<std::vector<std::uint8_t>> observed_boundaries;
  std::vector<std::string> observed_hashes;
  durations.reserve(settings.sample_count);
  observed_boundaries.reserve(settings.sample_count);
  observed_hashes.reserve(settings.sample_count);
  for (std::uint32_t sample = 0; sample < settings.sample_count; ++sample) {
    poison_destination(settings, destination);
    const std::uint64_t start = monotonic_raw_nanoseconds();
    for (std::uint32_t iteration = 0;
         iteration < settings.bandwidth_iterations_per_sample; ++iteration) {
      parallel_copy(settings, source, destination);
    }
    const std::uint64_t stop = monotonic_raw_nanoseconds();
    durations.push_back(stop - start);
    verify_openmp_workers(settings);
    observed_boundaries.push_back(boundary_bytes(destination, offsets));
    observed_hashes.push_back(sha256_bytes(destination.bytes()));
    if (observed_boundaries.back() != expected_boundaries ||
        observed_hashes.back() != source_sha256) {
      throw ProbeError(
          "parallel copy failed its poisoned full-buffer correctness witness");
    }
  }
  const std::uint64_t traffic = checked_product({2, settings.buffer_bytes});
  RawSampleSeries samples = derive_sample_series(
      settings.warmup_iterations, settings.bandwidth_iterations_per_sample,
      traffic, std::move(durations));
  return BandwidthMeasurement{
      .samples = std::move(samples),
      .witness =
          BandwidthWitness{
              .poison_offsets = offsets,
              .poison_bytes = poison_bytes,
              .expected_boundary_bytes = expected_boundaries,
              .observed_boundary_bytes = std::move(observed_boundaries),
              .source_sha256 = source_sha256,
              .observed_destination_sha256 = std::move(observed_hashes),
          },
  };
}

} // namespace kamerton::cpu_roof_probe
