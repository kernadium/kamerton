#include "roof_probe/identity.hpp"
#include "source_identity.hpp"

#include <sys/utsname.h>

#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "roof_probe/errors.hpp"
#include "roof_probe/evidence_bundle.hpp"
#include "roof_probe/gpu_errors.hpp"
#include "roof_probe/sha256.hpp"

namespace kamerton::roof_probe {
namespace {

[[nodiscard]] DeviceIdentity capture_device(const std::int32_t device_ordinal) {
  check_hip_device_discovery(hipSetDevice(device_ordinal), "hipSetDevice");
  hipDeviceProp_t properties{};
  check_hip(hipGetDeviceProperties(&properties, device_ordinal),
            "hipGetDeviceProperties");
  std::array<char, 64> pci_bus_id{};
  check_hip(hipDeviceGetPCIBusId(pci_bus_id.data(),
                                 static_cast<int>(pci_bus_id.size()),
                                 device_ordinal),
            "hipDeviceGetPCIBusId");
  if (properties.totalGlobalMem == 0) {
    throw ProbeError("ROCm reported zero bytes of global device memory");
  }
  // provenance: runtime_query; HIP device properties report actual L2 bytes.
  return DeviceIdentity{
      .ordinal = device_ordinal,
      .name = std::span(properties.name).data(),
      .architecture = std::span(properties.gcnArchName).data(),
      .pci_bus_id = pci_bus_id.data(),
      .total_global_memory_bytes =
          static_cast<std::uint64_t>(properties.totalGlobalMem),
      .l2_cache_bytes = require_device_l2_bytes(properties.l2CacheSize),
  };
}

template <typename Function>
[[nodiscard]] RuntimeLibraryIdentity library_identity(const Function symbol) {
  const auto path = hardware_limits::loaded_library_path(symbol);
  const auto observed = hardware_limits::authenticate_file(path);
  return RuntimeLibraryIdentity{
      .loaded_absolute_path = path,
      .sha256 = observed.sha256,
      .byte_count = observed.byte_count,
  };
}

[[nodiscard]] RuntimeIdentity capture_runtime() {
  int hip_runtime_version = 0;
  int hip_driver_version = 0;
  check_hip(hipRuntimeGetVersion(&hip_runtime_version), "hipRuntimeGetVersion");
  check_hip(hipDriverGetVersion(&hip_driver_version), "hipDriverGetVersion");
  std::size_t rocblas_version_size = 0;
  check_rocblas(rocblas_get_version_string_size(&rocblas_version_size),
                "rocblas_get_version_string_size");
  if (hip_runtime_version <= 0 || hip_driver_version <= 0 ||
      rocblas_version_size <= 1) {
    throw ProbeError("ROCm runtime version identity is incomplete");
  }
  std::vector<char> rocblas_version(rocblas_version_size);
  check_rocblas(rocblas_get_version_string(rocblas_version.data(),
                                           rocblas_version.size()),
                "rocblas_get_version_string");
  struct utsname platform{};
  if (::uname(&platform) != 0) {
    throw ProbeError("cannot authenticate the probe kernel identity");
  }
  return RuntimeIdentity{
      .hip_runtime_version = hip_runtime_version,
      .hip_driver_version = hip_driver_version,
      .rocblas_version = rocblas_version.data(),
      .compiler_id = KAMERTON_COMPILER_ID,
      .compiler_version = KAMERTON_COMPILER_VERSION,
      .build_type = KAMERTON_BUILD_TYPE,
      .kernel_release = std::span(platform.release).data(),
      .byte_order =
          std::endian::native == std::endian::little ? "little" : "big",
      .hip_library = library_identity(&hipRuntimeGetVersion),
      .rocblas_library = library_identity(&rocblas_gemm_ex),
  };
}

} // namespace

void require_runtime_libraries_unchanged(const RuntimeIdentity &runtime) {
  for (const auto &library : {runtime.hip_library, runtime.rocblas_library}) {
    if (std::filesystem::canonical(library.loaded_absolute_path) !=
            library.loaded_absolute_path ||
        std::filesystem::file_size(library.loaded_absolute_path) !=
            library.byte_count ||
        sha256_file(library.loaded_absolute_path) != library.sha256) {
      throw ProbeError(
          "actual loaded ROCm library bytes changed during measurement");
    }
  }
}

ExecutionBinding
capture_execution_binding(const std::filesystem::path &repository_root,
                          const std::filesystem::path &evidence_root,
                          const std::int32_t device_ordinal) {
  ExecutableIdentity executable = retain_executable_evidence({
      .repository_root = repository_root,
      .evidence_root = evidence_root,
      .executable_source = "/proc/self/exe",
  });
  DeviceIdentity device = capture_device(device_ordinal);
  RuntimeIdentity runtime = capture_runtime();
  const std::string source(hardware_limits::configured_source_identity());
  std::string digest =
      execution_binding_digest(executable, device, runtime, source);
  return ExecutionBinding{
      .executable = std::move(executable),
      .device = std::move(device),
      .runtime = std::move(runtime),
      .sha256 = std::move(digest),
      .source_json = source,
  };
}

} // namespace kamerton::roof_probe
