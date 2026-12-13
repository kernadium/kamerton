#include "cpu_roof_probe/measurements.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <dlfcn.h>
#include <limits>
#include <omp.h>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "cpu_roof_probe/clock.hpp"
#include "cpu_roof_probe/errors.hpp"
#include "cpu_roof_probe/evidence_bundle.hpp"
#include "cpu_roof_probe/sha256.hpp"

namespace kamerton::cpu_roof_probe {
namespace {

// contract: external ABI; CBLAS layout/transposition enum values (cblas.h).
constexpr int cblas_row_major = 101;
constexpr int cblas_no_transpose = 111;
// derived: IEEE binary32 quiet NaN, forces a full overwrite
// witness.
constexpr std::uint32_t compute_poison_bits = 0x7fc00001U;

using SgemmFunction = void (*)(int, int, int, int, int, int, float,
                               const float *, int, const float *, int, float,
                               float *, int);
using SbgemmFunction = void (*)(int, int, int, int, int, int, float,
                                const std::uint16_t *, int,
                                const std::uint16_t *, int, float, float *,
                                int);
using SetThreadCountFunction = void (*)(int);
using GetThreadCountFunction = int (*)();
using GetParallelFunction = int (*)();
using GetTextFunction = const char *(*)();

template <typename Function>
[[nodiscard]] Function load_function(void *handle, const char *name) {
  void *address = ::dlsym(handle, name);
  if (address == nullptr) {
    if (std::string_view(name) == "cblas_sbgemm") {
      throw CapabilityRefusal(
          "bf16_cblas_entrypoint_unavailable",
          "OpenBLAS omits cblas_sbgemm; no dtype substitute permitted");
    }
    throw ProbeError(std::string("OpenBLAS omits required symbol: ") + name);
  }
  // Linux/POSIX dlsym returns an object pointer for this verified callable
  // symbol; its ABI requires the typed function-pointer conversion.
  // Owner: tools.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  return reinterpret_cast<Function>(address);
}
class OpenBlas final {
public:
  OpenBlas(const std::filesystem::path &path, const std::uint32_t thread_count,
           const std::string &operand_format)
      : handle_(::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
    if (handle_ == nullptr) {
      const char *dynamic_loader_error = ::dlerror();
      throw ProbeError("cannot load requested OpenBLAS library: " +
                       std::string(dynamic_loader_error == nullptr
                                       ? "unknown error"
                                       : dynamic_loader_error));
    }
    try {
      if (operand_format == "bf16") {
        sbgemm_ = load_function<SbgemmFunction>(handle_, "cblas_sbgemm");
      } else {
        sgemm_ = load_function<SgemmFunction>(handle_, "cblas_sgemm");
      }
      set_threads_ = load_function<SetThreadCountFunction>(
          handle_, "openblas_set_num_threads");
      get_threads_ = load_function<GetThreadCountFunction>(
          handle_, "openblas_get_num_threads");
      get_parallel_ =
          load_function<GetParallelFunction>(handle_, "openblas_get_parallel");
      get_config_ =
          load_function<GetTextFunction>(handle_, "openblas_get_config");
      get_core_ =
          load_function<GetTextFunction>(handle_, "openblas_get_corename");
      set_threads_(static_cast<int>(thread_count));
      if (get_threads_() != static_cast<int>(thread_count)) {
        throw ProbeError("OpenBLAS did not retain the requested thread count");
      }
      // contract: external ABI; OpenBLAS get_parallel returns 2 for its OpenMP
      // build.
      if (get_parallel_() != 2) {
        throw ProbeError(
            "CPU compute roof requires an OpenBLAS OpenMP runtime");
      }
    } catch (...) {
      static_cast<void>(::dlclose(handle_));
      handle_ = nullptr;
      throw;
    }
  }
  ~OpenBlas() {
    if (handle_ != nullptr) {
      static_cast<void>(::dlclose(handle_));
    }
  }
  OpenBlas(const OpenBlas &) = delete;
  OpenBlas &operator=(const OpenBlas &) = delete;
  OpenBlas(OpenBlas &&) = delete;
  OpenBlas &operator=(OpenBlas &&) = delete;
  template <typename Element>
  void multiply(const MatrixDimensions &dimensions, const Element *left,
                const Element *right, float *output) const {
    const int rows = static_cast<int>(dimensions.rows);
    const int columns = static_cast<int>(dimensions.columns);
    const int contraction = static_cast<int>(dimensions.contraction);
    const auto function = [&] {
      if constexpr (std::is_same_v<Element, float>) {
        return sgemm_;
      } else {
        return sbgemm_;
      }
    }();
    function(cblas_row_major, cblas_no_transpose, cblas_no_transpose, rows,
             columns, contraction, 1.0F, left, contraction, right, columns,
             0.0F, output, columns);
  }

  [[nodiscard]] RuntimeIdentity identity() const {
    const auto blas_path = sbgemm_ == nullptr
                               ? hardware_limits::loaded_library_path(sgemm_)
                               : hardware_limits::loaded_library_path(sbgemm_);
    using OpenMpFunction = int (*)();
    const OpenMpFunction producer_openmp = &omp_get_thread_num;
    const OpenMpFunction blas_openmp =
        load_function<OpenMpFunction>(handle_, "omp_get_thread_num");
    const FileIdentity producer_openmp_identity =
        file_identity(hardware_limits::loaded_library_path(producer_openmp));
    const FileIdentity blas_openmp_identity =
        file_identity(hardware_limits::loaded_library_path(blas_openmp));
    if (producer_openmp_identity.origin_absolute_path !=
            blas_openmp_identity.origin_absolute_path ||
        producer_openmp_identity.sha256 != blas_openmp_identity.sha256 ||
        producer_openmp_identity.byte_count !=
            blas_openmp_identity.byte_count) {
      throw ProbeError(
          "producer and OpenBLAS loaded different OpenMP runtime bytes");
    }
    const char *config = get_config_();
    const char *core = get_core_();
    if (config == nullptr || core == nullptr) {
      throw ProbeError("OpenBLAS returned an empty runtime identity");
    }
    if (std::string_view(config).contains("USE64BITINT")) {
      throw ProbeError("CPU roof requires the actual LP64 CBLAS integer ABI");
    }
    return RuntimeIdentity{
        .blas_implementation = "OpenBLAS",
        .blas_config = config,
        .blas_core_name = core,
        .blas_parallel_kind = "openmp",
        .blas_thread_count = static_cast<std::uint32_t>(get_threads_()),
        .openmp_proc_bind =
            omp_get_proc_bind() == omp_proc_bind_true ? "true" : "false",
        .blas_library = file_identity(blas_path),
        .openmp_library = producer_openmp_identity,
    };
  }

private:
  void *handle_;
  SgemmFunction sgemm_{};
  SbgemmFunction sbgemm_{};
  SetThreadCountFunction set_threads_{};
  GetThreadCountFunction get_threads_{};
  GetParallelFunction get_parallel_{};
  GetTextFunction get_config_{};
  GetTextFunction get_core_{};
};

[[nodiscard]] std::size_t
checked_float_element_count(const std::uint64_t first,
                            const std::uint64_t second) {
  const std::uint64_t count = checked_product({first, second});
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw ProbeError("SGEMM matrix allocation exceeds process address range");
  }
  return static_cast<std::size_t>(count);
}

void require_compute_output(const std::vector<float> &output,
                            const float expected,
                            const std::string &expected_sha256,
                            std::vector<float> &observations,
                            std::vector<std::string> &hashes) {
  const float observed = output.front();
  const std::span<const float> values(output);
  const std::string digest = sha256_bytes(std::as_bytes(values));
  if (observed != expected || digest != expected_sha256) {
    throw ProbeError(
        "SGEMM output failed the poisoned full-output correctness witness");
  }
  observations.push_back(observed);
  hashes.push_back(digest);
}

void retain_runtime_libraries(const ProbeSettings &settings,
                              RuntimeIdentity &runtime_identity) {
  runtime_identity.blas_library =
      retain_file_in_evidence_store(settings, runtime_identity.blas_library);
  runtime_identity.openmp_library =
      retain_file_in_evidence_store(settings, runtime_identity.openmp_library);
}

} // namespace

ComputeMeasurement measure_compute(const ProbeSettings &settings,
                                   RuntimeIdentity &runtime_identity) {
  constexpr std::uint64_t maximum_exact_fp32_integer = 1U << 24U;
  if (settings.matrix.contraction > maximum_exact_fp32_integer) {
    throw ProbeError(
        "SGEMM contraction exceeds the exact fp32 correctness-witness range");
  }
  OpenBlas blas(settings.blas_library_path, settings.thread_count,
                settings.operand_format);
  runtime_identity = blas.identity();
  retain_runtime_libraries(settings, runtime_identity);
  const std::size_t left_count = checked_float_element_count(
      settings.matrix.rows, settings.matrix.contraction);
  const std::size_t right_count = checked_float_element_count(
      settings.matrix.contraction, settings.matrix.columns);
  const std::size_t output_count = checked_float_element_count(
      settings.matrix.rows, settings.matrix.columns);
  const bool use_bfloat16 = settings.operand_format == "bf16";
  std::vector<float> left(use_bfloat16 ? 0 : left_count, 1.0F);
  std::vector<float> right(use_bfloat16 ? 0 : right_count, 1.0F);
  // derived: IEEE bfloat16 encoding of 1.0, yielding the exact contraction
  // witness. Changing it changes expected GEMM output, not hardware admission.
  std::vector<std::uint16_t> left_bf16(use_bfloat16 ? left_count : 0, 0x3f80U);
  std::vector<std::uint16_t> right_bf16(use_bfloat16 ? right_count : 0,
                                        0x3f80U);
  std::vector<float> output(output_count, 0.0F);
  const auto execute = [&] {
    if (use_bfloat16) {
      blas.multiply(settings.matrix, left_bf16.data(), right_bf16.data(),
                    output.data());
    } else {
      blas.multiply(settings.matrix, left.data(), right.data(), output.data());
    }
  };
  const float expected = static_cast<float>(settings.matrix.contraction);
  const std::vector<float> expected_output(output_count, expected);
  const std::string expected_sha256 =
      sha256_bytes(std::as_bytes(std::span(expected_output)));
  const float poison = std::bit_cast<float>(compute_poison_bits);
  std::vector<float> observations;
  std::vector<std::string> hashes;
  for (std::uint32_t iteration = 0; iteration < settings.warmup_iterations;
       ++iteration) {
    std::ranges::fill(output, poison);
    execute();
    require_compute_output(output, expected, expected_sha256, observations,
                           hashes);
  }
  observations.clear();
  hashes.clear();
  std::vector<std::uint64_t> durations;
  durations.reserve(settings.sample_count);
  observations.reserve(settings.sample_count);
  hashes.reserve(settings.sample_count);
  for (std::uint32_t sample = 0; sample < settings.sample_count; ++sample) {
    std::ranges::fill(output, poison);
    const std::uint64_t start = monotonic_raw_nanoseconds();
    for (std::uint32_t iteration = 0;
         iteration < settings.compute_iterations_per_sample; ++iteration) {
      execute();
    }
    const std::uint64_t stop = monotonic_raw_nanoseconds();
    durations.push_back(stop - start);
    require_compute_output(output, expected, expected_sha256, observations,
                           hashes);
  }
  RawSampleSeries samples = derive_sample_series(
      settings.warmup_iterations, settings.compute_iterations_per_sample,
      sgemm_operations_per_iteration(settings.matrix), std::move(durations));
  return ComputeMeasurement{
      .samples = std::move(samples),
      .witness =
          ComputeWitness{
              .poison_bit_pattern = "0x7fc00001",
              .output_element_index = 0,
              .expected_value = expected,
              .observed_values = std::move(observations),
              .expected_output_sha256 = expected_sha256,
              .observed_output_sha256 = std::move(hashes),
          },
  };
}

} // namespace kamerton::cpu_roof_probe
