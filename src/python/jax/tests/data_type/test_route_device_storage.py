"""Route-selected device checks and host CPU BF16 storage authentication."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from kamerton_jax._internal import execution_device, jax_backend
from kamerton_jax.data_type import (
    DataTypeError,
    DataTypeErrorCode,
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
    TensorViewError,
    TensorViewErrorCode,
    validate_finite,
)
from kamerton_jax.kernels._direct_route import require_route_device
from kamerton_jax.kernels.errors import KernelError, KernelErrorCode


@pytest.fixture(autouse=True)
def gpu_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test on the default GPU selection and restore it afterwards."""
    monkeypatch.setattr(execution_device._SELECTION, "current", execution_device.ROCM_DEVICE)


def _host_array(values: np.ndarray) -> jax.Array:
    """Place host values on the CPU device explicitly, whatever the default device is."""
    array: jax.Array = jax.device_put(values, jax.devices("cpu")[0])
    return array


def _host_view(values: np.ndarray) -> TensorView:
    array = _host_array(values)
    return jax_backend.admit_array(array, NormalizedLayoutTransform.identity(array.ndim))


class WhenAHostCpuViewMeetsTheRouteCheck:
    @pytest.mark.parametrize(
        ("device", "admitted"),
        (
            pytest.param(execution_device.ROCM_DEVICE, False, id="gpu-route"),
            pytest.param(execution_device.CPU_DEVICE, True, id="cpu-route"),
        ),
    )
    def should_admit_the_host_view_only_when_the_cpu_route_is_selected(
        self,
        monkeypatch: pytest.MonkeyPatch,
        device: execution_device.ExecutionDevice,
        admitted: bool,
    ) -> None:
        # Given: one fp32 view on the host CPU and one selected route device class.
        view = _host_view(np.asarray([1.0], dtype=np.float32))
        monkeypatch.setattr(execution_device._SELECTION, "current", device)
        # When: the route device predicate inspects the view.
        observed = jax_backend.is_route_device(view)
        # Then: the GPU route never accepts host storage; the CPU route accepts only it.
        assert observed is admitted


class WhenTheCpuRouteAdmitsBfloat16Storage:
    def should_authenticate_the_dlpack_descriptor_when_a_host_bfloat16_array_is_admitted(
        self,
    ) -> None:
        # Given: one host CPU BF16 array, which exposes no Python buffer view.
        array = _host_array(np.asarray([1.0, -2.0], dtype=jnp.bfloat16))
        # When: the adapter admits it as a canonical row-major view.
        view = jax_backend.admit_array(array, NormalizedLayoutTransform.identity(1))
        # Then: its exact DLPack storage is admitted as BF16 on CPU device zero.
        assert view.descriptor.element_dtype is ElementDataType.BF16
        assert view.descriptor.shape_dimensions == (2,)
        assert jax_backend.device_identity(view) == ("kDLCPU", 0)

    def should_refuse_the_dlpack_descriptor_when_its_device_type_is_not_the_stated_one(
        self,
    ) -> None:
        # Given: the same host BF16 array, checked against the ROCm DLPack device type.
        array = _host_array(np.asarray([1.0, -2.0], dtype=jnp.bfloat16))
        pointer = int(array.unsafe_buffer_pointer())
        # When: its DLPack descriptor is authenticated for device type 10 (kDLROCM).
        with pytest.raises(TensorViewError) as failure:
            jax_backend._require_bfloat16_dlpack_storage(array, (1,), pointer, (10, 0))
        # Then: a descriptor on another device type is refused, never admitted.
        assert failure.value.code is TensorViewErrorCode.UNSUPPORTED_DEVICE_LAYOUT


class WhenARouteDeviceCheckRefuses:
    @pytest.mark.parametrize(
        ("device", "code", "name"),
        (
            pytest.param(
                execution_device.ROCM_DEVICE,
                KernelErrorCode.ROCM_DEVICE_REQUIRED,
                "ROCm",
                id="gpu-route",
            ),
            pytest.param(
                execution_device.CPU_DEVICE,
                KernelErrorCode.CPU_DEVICE_REQUIRED,
                "CPU",
                id="cpu-route",
            ),
        ),
    )
    def should_name_the_selected_device_when_a_kernel_meets_an_off_route_view(
        self,
        monkeypatch: pytest.MonkeyPatch,
        device: execution_device.ExecutionDevice,
        code: KernelErrorCode,
        name: str,
    ) -> None:
        # Given: a host view that the route predicate reports as off the selected route.
        view = _host_view(np.asarray([1.0], dtype=np.float32))
        monkeypatch.setattr(execution_device._SELECTION, "current", device)
        monkeypatch.setattr(jax_backend, "is_route_device", lambda _view: False)
        # When: a direct kernel route checks its operand's device.
        with pytest.raises(KernelError) as failure:
            require_route_device(view, "the direct JAX matrix route")
        # Then: the refusal keeps the GPU wording and gives the CPU route its own.
        assert failure.value.code is code
        assert str(failure.value) == (
            f"the direct JAX matrix route requires an executed {name} device"
        )

    def should_refuse_with_the_cpu_code_when_a_dtype_operation_meets_a_non_cpu_view(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the CPU route and a view whose live device reads as ROCm.
        view = _host_view(np.asarray([1.0], dtype=np.float32))
        monkeypatch.setattr(execution_device._SELECTION, "current", execution_device.CPU_DEVICE)
        monkeypatch.setattr(jax_backend, "_device_key", lambda _array: ("kDLROCM", 0))
        # When: finite validation reaches its device port.
        with pytest.raises(DataTypeError) as failure:
            validate_finite(view)
        # Then: the refusal names the CPU route's device instead of executing elsewhere.
        assert failure.value.code is DataTypeErrorCode.CPU_DEVICE_REQUIRED
        assert str(failure.value) == "JAX tensor dtype operations require an executed CPU device"
