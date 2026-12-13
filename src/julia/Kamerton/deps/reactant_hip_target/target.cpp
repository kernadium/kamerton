#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstring>
#include <dlfcn.h>

namespace {
template <typename Function>
Function hip_function(void *runtime, const char *name, void *&address) {
  address = dlsym(runtime, name);
  // POSIX dlsym conversion uses the installed HIP header's exact function type.
  // Owner: Julia runtime; this helper performs no numerical work.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  return reinterpret_cast<Function>(address);
}
} // namespace

// Private ABI, not a protocol schema. Only this header-compiled translation
// unit handles hipDeviceProp_t. No Julia struct layout or gcnArchName offset is
// assumed.
extern "C" __attribute__((visibility("default"))) int
kamerton_reactant_hip_target(void *executed_runtime, int ordinal,
                             int *queried_ordinal, int *runtime_version,
                             char *target, std::size_t target_capacity,
                             char *runtime_path, std::size_t path_capacity) {
  if (executed_runtime == nullptr || ordinal < 0 ||
      queried_ordinal == nullptr || runtime_version == nullptr ||
      target == nullptr || target_capacity == 0 || runtime_path == nullptr ||
      path_capacity == 0) {
    return -1;
  }
  *queried_ordinal = -1;
  *runtime_version = 0;
  target[0] = '\0';
  runtime_path[0] = '\0';
  // The pinned Reactant library uses RTLD_DEEPBIND. Resolve only these fixed
  // symbols through its retained handle, not the bridge's/global link scope.
  void *query_symbol = nullptr;
  void *version_symbol = nullptr;
  const auto query = hip_function<decltype(&hipGetDeviceProperties)>(
      executed_runtime, "hipGetDevicePropertiesR0600", query_symbol);
  const auto query_version = hip_function<decltype(&hipRuntimeGetVersion)>(
      executed_runtime, "hipRuntimeGetVersion", version_symbol);
  if (query == nullptr || query_version == nullptr) {
    return -5;
  }
  Dl_info library{};
  Dl_info version_library{};
  if (dladdr(query_symbol, &library) == 0 ||
      dladdr(version_symbol, &version_library) == 0 ||
      library.dli_fname == nullptr ||
      library.dli_fbase != version_library.dli_fbase) {
    return -3;
  }
  hipDeviceProp_t properties{};
  // The installed header selects hipGetDevicePropertiesR0600. The ordinal is
  // already in this process's HIP-visible namespace; never remap it again.
  const auto status = query(&properties, ordinal);
  if (status != hipSuccess) {
    return static_cast<int>(status);
  }
  const auto version_status = query_version(runtime_version);
  if (version_status != hipSuccess) {
    return static_cast<int>(version_status);
  }
  const auto *end = static_cast<const char *>(std::memchr(
      &properties.gcnArchName[0], '\0', sizeof(properties.gcnArchName)));
  if (end == nullptr || end == &properties.gcnArchName[0]) {
    return -2;
  }
  const auto target_length =
      static_cast<std::size_t>(end - &properties.gcnArchName[0]);
  const auto path_length = std::strlen(library.dli_fname);
  if (target_length >= target_capacity || path_length == 0 ||
      path_length >= path_capacity) {
    return -4;
  }
  std::memcpy(target, &properties.gcnArchName[0], target_length + 1);
  std::memcpy(runtime_path, library.dli_fname, path_length + 1);
  *queried_ordinal = ordinal;
  return 0;
}

// Cache identity uses the same executed runtime handle as the physical target
// join. No Julia-side device structure or UUID layout is used to query the
// runtime.
extern "C" __attribute__((visibility("default"))) int
kamerton_reactant_hip_autotune_identity(void *executed_runtime, int ordinal,
                                        int *driver_version,
                                        unsigned char *uuid_bytes,
                                        std::size_t uuid_capacity) {
  if (executed_runtime == nullptr || ordinal < 0 || driver_version == nullptr ||
      uuid_bytes == nullptr || uuid_capacity != sizeof(hipUUID)) {
    return -1;
  }
  void *driver_symbol = nullptr;
  void *uuid_symbol = nullptr;
  const auto *const runtime_symbol =
      dlsym(executed_runtime, "hipRuntimeGetVersion");
  const auto query_driver = hip_function<decltype(&hipDriverGetVersion)>(
      executed_runtime, "hipDriverGetVersion", driver_symbol);
  const auto query_uuid = hip_function<decltype(&hipDeviceGetUuid)>(
      executed_runtime, "hipDeviceGetUuid", uuid_symbol);
  if (query_driver == nullptr || query_uuid == nullptr) {
    return -5;
  }
  Dl_info driver_library{};
  Dl_info uuid_library{};
  Dl_info runtime_library{};
  if (dladdr(driver_symbol, &driver_library) == 0 ||
      dladdr(uuid_symbol, &uuid_library) == 0 ||
      dladdr(runtime_symbol, &runtime_library) == 0 ||
      driver_library.dli_fbase != uuid_library.dli_fbase ||
      driver_library.dli_fbase != runtime_library.dli_fbase) {
    return -3;
  }
  hipUUID uuid{};
  const auto driver_status = query_driver(driver_version);
  if (driver_status != hipSuccess) {
    return static_cast<int>(driver_status);
  }
  const auto uuid_status = query_uuid(&uuid, ordinal);
  if (uuid_status != hipSuccess) {
    return static_cast<int>(uuid_status);
  }
  std::memcpy(uuid_bytes, &uuid, sizeof(uuid));
  return 0;
}
