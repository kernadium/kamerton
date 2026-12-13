#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "roof_probe/errors.hpp"
#include "roof_probe/full_output.hpp"
#include "roof_probe/gpu_errors.hpp"
#include "roof_probe/gpu_resources.hpp"
#include "roof_probe/gpu_sampling.hpp"
#include "roof_probe/measurements.hpp"
#include "roof_probe/sha256.hpp"
#include "roof_probe/statistics.hpp"

namespace kamerton::roof_probe {
namespace {

[[nodiscard]] std::uint64_t matrix_bytes(const std::uint64_t first,
                                         const std::uint64_t second,
                                         const std::string &format) {
  const std::uint64_t factors[] = {first, second, format == "bf16" ? 2U : 4U};
  return checked_product(factors);
}

struct MatrixStorage final {
  DeviceBuffer left;
  DeviceBuffer right;
  DeviceBuffer output;

  explicit MatrixStorage(const ProbeSettings &settings)
      : left(matrix_bytes(settings.compute_dimensions.rows,
                          settings.compute_dimensions.contraction,
                          settings.operand_format)),
        right(matrix_bytes(settings.compute_dimensions.contraction,
                           settings.compute_dimensions.columns,
                           settings.operand_format)),
        output(matrix_bytes(settings.compute_dimensions.rows,
                            settings.compute_dimensions.columns,
                            settings.output_format)) {}
};

void enqueue_gemm(const ProbeSettings &settings, const RocblasHandle &handle,
                  const MatrixStorage &storage) {
  constexpr float alpha = 1.0F;
  constexpr float beta = 0.0F;
  const auto rows = static_cast<rocblas_int>(settings.compute_dimensions.rows);
  const auto columns =
      static_cast<rocblas_int>(settings.compute_dimensions.columns);
  const auto contraction =
      static_cast<rocblas_int>(settings.compute_dimensions.contraction);
  const auto operand = settings.operand_format == "bf16"
                           ? rocblas_datatype_bf16_r
                           : rocblas_datatype_f32_r;
  const auto output = settings.output_format == "bf16" ? rocblas_datatype_bf16_r
                                                       : rocblas_datatype_f32_r;
  check_rocblas(rocblas_gemm_ex(
                    handle.get(), rocblas_operation_none,
                    rocblas_operation_none, rows, columns, contraction, &alpha,
                    storage.left.data(), operand, rows, storage.right.data(),
                    operand, contraction, &beta, storage.output.data(), output,
                    rows, storage.output.data(), output, rows,
                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                "rocblas_gemm_ex exact requested formats (no fallback)");
}

void initialize_operand(const HipStream &stream, DeviceBuffer const &target,
                        const std::string &format) {
  if (target.byte_count() > std::numeric_limits<std::size_t>::max()) {
    throw ProbeError("matrix witness exceeds host address range");
  }
  if (format == "bf16") {
    const std::vector<std::uint16_t> values(
        (target.byte_count() / 2U),
        // derived: bfloat16 one; changing
        // it changes the contraction witness.
        0x3f80U);
    check_hip(hipMemcpyAsync(target.data(), values.data(), target.byte_count(),
                             hipMemcpyHostToDevice, stream.get()),
              "initialize BF16 ones");
    check_hip(hipStreamSynchronize(stream.get()), "finish BF16 initialization");
  } else {
    const std::vector<float> values((target.byte_count() / 4U), 1.0F);
    check_hip(hipMemcpyAsync(target.data(), values.data(), target.byte_count(),
                             hipMemcpyHostToDevice, stream.get()),
              "initialize FP32 ones");
    check_hip(hipStreamSynchronize(stream.get()), "finish FP32 initialization");
  }
}

void poison_output(const HipStream &stream, DeviceBuffer const &output,
                   const std::vector<std::byte> &poison) {
  check_hip(hipMemcpyAsync(output.data(), poison.data(), poison.size(),
                           hipMemcpyHostToDevice, stream.get()),
            "poison every compute output byte");
  check_hip(hipStreamSynchronize(stream.get()), "finish full output poisoning");
}

} // namespace

ComputeMeasurement measure_compute_roof(const ProbeSettings &settings) {
  // The independent dense-ones oracle and poison cover the COMPLETE output.
  const std::vector<std::byte> expected = expected_compute_output(settings);
  const std::vector<std::byte> poison = poisoned_compute_output(settings);
  MatrixStorage storage(settings);
  HipStream stream;
  RocblasHandle handle(stream.get());
  check_rocblas(
      rocblas_set_pointer_mode(handle.get(), rocblas_pointer_mode_host),
      "rocblas_set_pointer_mode");
  initialize_operand(stream, storage.left, settings.operand_format);
  initialize_operand(stream, storage.right, settings.operand_format);
  auto measured = measure_verified_gpu_samples(
      settings, stream, storage.output, expected,
      settings.compute_iterations_per_sample,
      sgemm_operations_per_iteration(settings.compute_dimensions),
      [&] { poison_output(stream, storage.output, poison); },
      [&] { enqueue_gemm(settings, handle, storage); });
  return ComputeMeasurement{
      .samples = std::move(measured.samples),
      .witness = std::move(measured.witness),
  };
}

} // namespace kamerton::roof_probe
