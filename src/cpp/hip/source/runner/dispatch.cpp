#include "kamerton/hip/runner/dispatch.hpp"

#include <array>
#include <string>
#include <string_view>
#include <utility>

#include "../backend/hip_device/hip_execution_routes.hpp"
#include "kamerton/hip/runner/runner_error.hpp"
#include "kamerton/runner/request_validation.hpp"
#include "runner_internal.hpp"

namespace kamerton::hip::runner {
namespace {

using configuration::NumericDataType;

constexpr const auto &execution_routes = backend::detail::hip_execution_routes;
constexpr const auto &bf16_route = execution_routes.bf16;

[[noreturn]] void fail(RunnerErrorCode code, std::string_view message) {
  throw RunnerError(code, message);
}

struct ExpectedIdentity final {
  std::string_view value;
  std::string_view role;
};

void require_identity(std::string_view observed, ExpectedIdentity expected) {
  if (observed != expected.value) {
    fail(RunnerErrorCode::invalid_execution,
         std::string(expected.role) + " is not an admitted execution identity");
  }
}

[[nodiscard]] NumericDataType resolve_compute_data_type(
    const ::kamerton::contracts::protocol::RequestedExecution &requested) {
  require_identity(
      requested.target().configuration_id,
      {.value = bf16_route.configuration_id, .role = "configuration_id"});
  require_identity(
      requested.data_types().compute,
      {.value = bf16_route.compute_dtype, .role = "compute_dtype"});
  require_identity(
      requested.data_types().storage,
      {.value = bf16_route.compute_dtype, .role = "storage_dtype"});
  return bf16_route.compute_data_type;
}

[[nodiscard]] configuration::ExecutionConfiguration resolve_execution(
    const ::kamerton::contracts::protocol::RequestedExecution &requested) {
  const auto &target = requested.target();
  const auto &dtypes = requested.data_types();
  if (dtypes.master == "fp16" || dtypes.compute == "fp16" ||
      dtypes.accumulation == "fp16" || dtypes.storage == "fp16") {
    throw configuration::TrainingRecipeDataTypeError(
        "fp16_not_in_training_recipe");
  }
  const NumericDataType compute_data_type =
      resolve_compute_data_type(requested);
  const auto provider = bf16_route.provider_id;
  const auto &routes = execution_routes;
  const std::string_view materialization =
      requested.materialization_permission();
  const auto checks = std::to_array<std::array<std::string_view, 3U>>({
      {target.engine_id, routes.engine_id, "engine_id"},
      {target.backend_id, routes.backend_id, "backend_id"},
      {target.provider_id, provider, "provider_id"},
      {target.target_id, routes.target_id, "target_id"},
      {target.device_id, routes.device_id, "device_id"},
      {dtypes.master, routes.master_dtype, "master_dtype"},
      {dtypes.accumulation, routes.accumulation_dtype, "accumulation_dtype"},
      {
          materialization,
          routes.materialization_permission,
          "materialization_permission",
      },
  });
  for (const auto &[observed, expected_value, role] : checks) {
    require_identity(observed, {.value = expected_value, .role = role});
  }
  return configuration::ExecutionConfiguration(
      configuration::ExecutionTarget{
          .engine_id = std::string(execution_routes.engine_id),
          .backend_id = std::string(execution_routes.backend_id),
          .provider_id = std::string(provider),
          .configuration_id = target.configuration_id,
          .target_id = std::string(execution_routes.target_id),
          .device_id = std::string(execution_routes.device_id),
      },
      configuration::ExecutionDataTypes{
          .master = NumericDataType::fp32,
          .compute = compute_data_type,
          .accumulation = NumericDataType::fp32,
          .storage = compute_data_type,
      },
      std::string(execution_routes.materialization_permission));
}

} // namespace

bool detail::is_protocol_verb(std::string_view value) noexcept {
  return ::kamerton::runner::find_protocol_command(value).has_value();
}

detail::JsonValue::Array detail::declared_execution_routes() {
  JsonValue::Array declarations;
  for (const auto &route : execution_routes.routes()) {
    const auto compute = route.compute_dtype;
    const std::array<std::pair<std::string_view, std::string_view>, 11> fields{
        {
            {"accumulation_dtype", execution_routes.accumulation_dtype},
            {"backend_id", execution_routes.backend_id},
            {"compute_dtype", compute},
            {"configuration_id", route.configuration_id},
            {"device_id", execution_routes.device_id},
            {"engine_id", execution_routes.engine_id},
            {"master_dtype", execution_routes.master_dtype},
            {
                "materialization_permission",
                execution_routes.materialization_permission,
            },
            {"provider_id", route.provider_id},
            {"storage_dtype", compute},
            {"target_id", execution_routes.target_id},
        },
    };
    JsonObject object;
    for (const auto &[name, value] : fields) {
      object.names.emplace_back(name);
      object.values.push_back({.storage = std::string(value)});
    }
    JsonValue declaration{.storage = std::move(object)};
    // Use the same execution admission as requests, not a second route policy.
    static_cast<void>(
        resolve_execution(parse_requested_execution(declaration)));
    declarations.push_back(std::move(declaration));
  }
  return declarations;
}

DispatchSelection::DispatchSelection(
    ProtocolCommand route, configuration::ExecutionConfiguration execution)
    : route_(route), execution_(std::move(execution)) {}

std::string DispatchSelection::route_id() const {
  return std::string(execution_routes.engine_id) + "." +
         std::string(::kamerton::runner::protocol_verb(route_));
}

DispatchSelection
dispatch(const ::kamerton::contracts::protocol::RunnerRequest &request) {
  const ProtocolCommand route =
      ::kamerton::runner::validate_request_envelope_and_artifacts(request);
  ::kamerton::runner::validate_request_verb_shape(request, route);
  return DispatchSelection(route,
                           resolve_execution(request.requested_execution()));
}

} // namespace kamerton::hip::runner
