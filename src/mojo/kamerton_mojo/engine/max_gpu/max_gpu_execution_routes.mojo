"""Named MAX execution tuple shared by owner and runner admission.

Pure tuple admission is not physical dtype support or route qualification.
fp16 storage presence never admits an fp16 numerical execution.
"""

from kamerton_mojo.configuration import ExecutionConfiguration, ExecutionRoute


@fieldwise_init
struct MaxGpuForwardRoute(ImplicitlyCopyable):
    var route: ExecutionRoute
    var master: String
    var compute: String
    var accumulation: String
    var storage: String
    var materialization: String

    @staticmethod
    def from_execution(execution: ExecutionConfiguration) -> Self:
        return Self(
            route=execution.route(),
            master=execution.master_data_type().identifier(),
            compute=execution.compute_data_type().identifier(),
            accumulation=execution.accumulation_data_type().identifier(),
            storage=execution.storage_data_type().identifier(),
            materialization=execution.materialization_permission(),
        )


def max_gpu_compute_route_admitted(dtype: String) -> Bool:
    return dtype == "bf16" or dtype == "fp32"


def max_gpu_forward_numeric_route_admitted(
    route: MaxGpuForwardRoute,
) -> Bool:
    return (
        route.route.engine_id() == "mojo"
        and route.master == "fp32"
        and route.accumulation == "fp32"
        and max_gpu_compute_route_admitted(route.compute)
        and route.storage == route.compute
        and route.materialization == "forbid"
    )


def max_gpu_forward_target_route_admitted(
    route: MaxGpuForwardRoute,
) -> Bool:
    return (
        route.route.backend_id() == "gpu_max"
        and route.route.provider_id() == "project_owned_max"
        and route.route.configuration_id() == "mojo_gpu_max_" + route.compute
        and route.route.target_id() == "gpu"
        and route.route.device_id() == "hip_gpu0"
    )
