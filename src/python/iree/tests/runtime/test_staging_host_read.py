"""Independent proofs that python_iree host reads never invoke IREE's host-import path."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Never, cast

import numpy as np
import pytest
from engine.qualification.jax_exported_qualification_support import (
    _decode_pack_map,
    _record_to_array,
    export_scenario_stablehlo_bundle,
)
from kamerton_canonical.configuration import parse_configuration, validate_configuration
from kamerton_canonical.runner.protocol.protocol_records import decode_freeze_selection_json
from kamerton_python_shared.optimizer.program.input_signatures import (
    decode_frozen_cohort_ordinals,
)
from kamerton_python_test_support.graph_qualification import load_scenario_case_bundle
from numpy.typing import NDArray

from kamerton_iree._internal import iree_hal_api
from kamerton_iree._internal.iree_hal_api import (
    NativeStagingReadModule,
    staging_read_runtime_api,
)
from kamerton_iree._internal.iree_runtime_api import runtime_api
from kamerton_iree.engine.jax_exported import (
    execute_exported_graph,
    execute_exported_optimizer_step,
)
from kamerton_iree.kernels import execution_target
from kamerton_iree.kernels.errors import KernelError, KernelErrorCode
from kamerton_iree.kernels.execution_owner import KernelExecutionOwner
from kamerton_iree.kernels.execution_target import LOCAL_TASK_TARGET
from kamerton_iree.kernels.native_ports import (
    NativeDeviceArray,
    NativeHalAllocator,
    NativeHalBuffer,
    NativeHalDevice,
    NativeHalFence,
    NativeHalFenceFactory,
    NativeHalSemaphore,
)
from kamerton_iree.kernels.runtime_owner import _default_runtime
from kamerton_iree.kernels.storage_port import (
    array_metadata_operations,
    read_device_array_to_host,
    read_device_arrays_batched,
)
from runtime.llvm_cpu_test_support import load_llvm_cpu_module

SOURCE_ROOT = Path(__file__).resolve().parents[5]

_MULTI_DTYPE_MODULE = """
module {
  func.func @values() -> (
      tensor<2x2xf32>, tensor<2x2xbf16>, tensor<4xui8>, tensor<2xui32>, tensor<i1>, tensor<i1>
  ) {
    %f32_bits = stablehlo.constant dense<[[1065353216, 2147483648], [2097152, 3223322624]]>
        : tensor<2x2xui32>
    %f32 = stablehlo.bitcast_convert %f32_bits : (tensor<2x2xui32>) -> tensor<2x2xf32>
    %bf16_bits = stablehlo.constant dense<[[16256, 32768], [16320, 49184]]> : tensor<2x2xui16>
    %bf16 = stablehlo.bitcast_convert %bf16_bits : (tensor<2x2xui16>) -> tensor<2x2xbf16>
    %u8 = stablehlo.constant dense<[0, 127, 128, 255]> : tensor<4xui8>
    %u32 = stablehlo.constant dense<[0, 3735928559]> : tensor<2xui32>
    %ok = stablehlo.constant dense<true> : tensor<i1>
    %bad = stablehlo.constant dense<false> : tensor<i1>
    return %f32, %bf16, %u8, %u32, %ok, %bad
        : tensor<2x2xf32>, tensor<2x2xbf16>, tensor<4xui8>, tensor<2xui32>, tensor<i1>, tensor<i1>
  }
}
"""

_HIP_ADD_MODULE = """
module @hip_staging_probe {
  func.func public @main(%left: tensor<16x64xf32>, %right: tensor<16x64xf32>) -> tensor<16x64xf32> {
    %sum = stablehlo.add %left, %right : tensor<16x64xf32>
    return %sum : tensor<16x64xf32>
  }
}
"""

_EXPECTED_F32_WORDS = np.array(
    [[0x3F800000, 0x80000000], [0x00200000, 0xC0200000]], dtype=np.uint32
)
_EXPECTED_BF16_WORDS = np.array([[0x3F80, 0x8000], [0x3FC0, 0xC020]], dtype=np.uint16)
_EXPECTED_U8 = np.array([0, 127, 128, 255], dtype=np.uint8)
_EXPECTED_U32 = np.array([0, 0xDEADBEEF], dtype=np.uint32)


def _bfloat16_numpy_dtype() -> np.dtype[Any]:
    return np.dtype("bfloat16")


def _bind_bfloat16_array_metadata(value: NativeDeviceArray) -> NativeDeviceArray:
    ireert = array_metadata_operations()
    if type(value) is not ireert.DeviceArray or int(value._buffer_view.element_type) != int(
        ireert.HalElementType.BFLOAT_16
    ):
        raise KernelError(
            KernelErrorCode.RUNTIME_FAILURE,
            "IREE result is not a BFLOAT_16 device array",
        )
    value._override_dtype = _bfloat16_numpy_dtype()
    value._get_raw_dtype = _bfloat16_numpy_dtype
    return value


class _SpyAllocator:
    def __init__(self, wrapped: NativeHalAllocator) -> None:
        self._wrapped = wrapped
        self.allocations: list[tuple[int, int, int]] = []

    def allocate_buffer(
        self, memory_type: int, allowed_usage: int, allocation_size: int
    ) -> NativeHalBuffer:
        self.allocations.append((memory_type, allowed_usage, allocation_size))
        return self._wrapped.allocate_buffer(
            memory_type=memory_type,
            allowed_usage=allowed_usage,
            allocation_size=allocation_size,
        )

    def import_host_allocation(self, *_args: object, **_kwargs: object) -> Never:
        raise AssertionError("forbidden import_host_allocation called")


class _SpyDevice:
    def __init__(self, wrapped: NativeHalDevice) -> None:
        self._wrapped = wrapped
        self._allocator = _SpyAllocator(wrapped.allocator)
        self.queue_copies = 0

    @property
    def allocator(self) -> _SpyAllocator:
        return self._allocator

    def create_semaphore(self, initial_value: int) -> NativeHalSemaphore:
        return self._wrapped.create_semaphore(initial_value)

    def queue_copy(
        self,
        source_buffer: NativeHalBuffer,
        target_buffer: NativeHalBuffer,
        wait_semaphores: NativeHalFence,
        signal_semaphores: NativeHalFence,
    ) -> None:
        self.queue_copies += 1
        unwrapped_signal = (
            signal_semaphores._wrapped
            if isinstance(signal_semaphores, _UnsignaledFence)
            else signal_semaphores
        )
        self._wrapped.queue_copy(
            source_buffer,
            target_buffer,
            wait_semaphores=wait_semaphores,
            signal_semaphores=unwrapped_signal,
        )


def _forbid_device_array_host_import(monkeypatch: pytest.MonkeyPatch) -> None:
    device_array_cls = runtime_api().device_array_type

    def _forbidden(*_args: object, **_kwargs: object) -> Never:
        raise AssertionError("forbidden IREE host-import read path called")

    for method in ("to_host", "_copy_to_host", "_transfer_to_host", "__array__"):
        monkeypatch.setattr(device_array_cls, method, _forbidden)


def _fresh_multi_dtype_outputs() -> tuple[NativeDeviceArray, ...]:
    module = load_llvm_cpu_module(_MULTI_DTYPE_MODULE)
    outputs = cast(tuple[NativeDeviceArray, ...], module.values())
    f32, bf16, u8, u32, ok_flag, bad_flag = outputs
    return f32, _bind_bfloat16_array_metadata(bf16), u8, u32, ok_flag, bad_flag


def _wrap_device_for_staging(
    arrays: tuple[NativeDeviceArray, ...], monkeypatch: pytest.MonkeyPatch
) -> _SpyDevice:
    spy_device = _SpyDevice(arrays[0]._device)
    monkeypatch.setattr(iree_hal_api, "_buffer_is_host_mappable", lambda *_args: False)
    for item in arrays:
        item._device = cast(NativeHalDevice, spy_device)
    return spy_device


def _baseline_to_host_copies() -> tuple[NDArray[Any], ...]:
    outputs = _fresh_multi_dtype_outputs()
    return tuple(np.array(item.to_host(), copy=True) for item in outputs)


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("mappable-direct", id="mappable-direct"),
        pytest.param("forced-staging", id="forced-staging"),
    ],
)
def test_should_read_device_arrays_without_host_import_when_mappable_or_staged(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    # Given: real pinned IREE outputs across f32/bf16/u8/u32/i1 plus a forbidden-import trap.
    baseline_hosts = _baseline_to_host_copies()
    outputs = _fresh_multi_dtype_outputs()
    spy_device = (
        _wrap_device_for_staging(outputs, monkeypatch) if mode == "forced-staging" else None
    )
    _forbid_device_array_host_import(monkeypatch)

    # When: every result is read through the shared host-readback helper.
    f32_arr, bf16_arr, u8_arr, u32_arr, ok_arr, bad_arr = outputs
    observed_f32 = read_device_array_to_host(f32_arr)
    observed_bf16 = read_device_array_to_host(bf16_arr)
    observed_u8 = read_device_array_to_host(u8_arr)
    observed_u32 = read_device_array_to_host(u32_arr)
    observed_ok = bool(read_device_array_to_host(ok_arr).item())
    observed_bad = bool(read_device_array_to_host(bad_arr).item())

    # Then: every bit pattern matches literal IEEE-754/integer expectations and to_host() baseline,
    # returned buffers are fresh owned C-contiguous arrays, and no host-import path ran.
    np.testing.assert_array_equal(observed_f32.view(np.uint32), _EXPECTED_F32_WORDS)
    np.testing.assert_array_equal(observed_bf16.view(np.uint16), _EXPECTED_BF16_WORDS)
    np.testing.assert_array_equal(observed_u8, _EXPECTED_U8)
    np.testing.assert_array_equal(observed_u32, _EXPECTED_U32)
    assert observed_ok is True
    assert observed_bad is False
    for observed, baseline in zip(
        (observed_f32, observed_bf16, observed_u8, observed_u32), baseline_hosts[:4], strict=True
    ):
        assert observed.dtype == baseline.dtype
        assert observed.flags.owndata and observed.flags.c_contiguous
        np.testing.assert_array_equal(observed.view(np.uint8), baseline.view(np.uint8))
    if spy_device is not None:
        api = staging_read_runtime_api()
        expected_mem = int(api.MemoryType.HOST_LOCAL) | int(api.MemoryType.DEVICE_VISIBLE)
        expected_usage = int(api.BufferUsage.TRANSFER_TARGET) | int(api.BufferUsage.MAPPING_SCOPED)
        assert spy_device.queue_copies == 6
        assert len(spy_device.allocator.allocations) == 6
        assert all(
            mem == expected_mem and usage == expected_usage
            for mem, usage, _size in spy_device.allocator.allocations
        )


def test_should_chain_batched_staging_copies_onto_one_semaphore_when_forced_staging_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: six multi-dtype device outputs forced through the staging-buffer path.
    baseline_hosts = _baseline_to_host_copies()
    outputs = _fresh_multi_dtype_outputs()
    spy_device = _wrap_device_for_staging(outputs, monkeypatch)
    _forbid_device_array_host_import(monkeypatch)
    semaphores_created = 0
    original_create_semaphore = spy_device.create_semaphore

    def counted_semaphore(initial_value: int) -> NativeHalSemaphore:
        nonlocal semaphores_created
        semaphores_created += 1
        return original_create_semaphore(initial_value)

    monkeypatch.setattr(spy_device, "create_semaphore", counted_semaphore)

    # When: all six arrays are read via read_device_arrays_batched.
    batched = read_device_arrays_batched(outputs)

    # Then: all six buffers copy onto one shared semaphore/fence wait with exact host bits.
    assert semaphores_created == 1
    assert spy_device.queue_copies == 6
    assert len(spy_device.allocator.allocations) == 6
    assert len(batched) == 6
    for observed, baseline in zip(batched[:4], baseline_hosts[:4], strict=True):
        assert observed.dtype == baseline.dtype
        assert observed.flags.owndata and observed.flags.c_contiguous
        np.testing.assert_array_equal(observed.view(np.uint8), baseline.view(np.uint8))
    assert bool(batched[4].item()) is True
    assert bool(batched[5].item()) is False


def test_should_trigger_guard_when_forbidden_to_host_or_implicit_asarray_is_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a real pinned IREE output and the same host-import refusal trap.
    f32_arr, _bf16, _u8, _u32, ok_arr, _bad = _fresh_multi_dtype_outputs()
    _forbid_device_array_host_import(monkeypatch)

    # When: direct DeviceArray.to_host() and implicit np.asarray() are attempted.
    with pytest.raises(AssertionError, match="forbidden IREE host-import read path called") as e1:
        f32_arr.to_host()
    with pytest.raises(AssertionError, match="forbidden IREE host-import read path called") as e2:
        _ = np.asarray(ok_arr)

    # Then: both forbidden host-import entry points fail closed with the guard error.
    assert "forbidden IREE host-import read path called" in str(e1.value)
    assert "forbidden IREE host-import read path called" in str(e2.value)


class _UnsignaledFence:
    def __init__(self, wrapped: NativeHalFence) -> None:
        self._wrapped = wrapped

    def wait(self, timeout: int | None = None, deadline: int | None = None) -> bool:
        self._wrapped.wait(timeout=timeout, deadline=deadline)
        return False


class _UnsignaledFenceFactory:
    def __init__(self, wrapped: NativeHalFenceFactory) -> None:
        self._wrapped = wrapped

    def create_at(self, semaphore: NativeHalSemaphore, value: int) -> NativeHalFence:
        fence = self._wrapped.create_at(semaphore, value)
        return _UnsignaledFence(fence) if value == 1 else fence


def test_should_refuse_staging_read_when_copy_fence_wait_returns_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a forced-staging read whose signal fence reports wait() -> False.
    f32_arr, *_rest = _fresh_multi_dtype_outputs()
    _wrap_device_for_staging((f32_arr,), monkeypatch)
    real_api = staging_read_runtime_api()

    class _FakeStagingApi:
        HalFence = _UnsignaledFenceFactory(real_api.HalFence)
        MemoryType = real_api.MemoryType
        BufferUsage = real_api.BufferUsage

    monkeypatch.setattr(
        iree_hal_api,
        "staging_read_runtime_api",
        lambda: cast(NativeStagingReadModule, _FakeStagingApi()),
    )
    _forbid_device_array_host_import(monkeypatch)

    # When: reading the array through the staging path with an unsignaled wait result.
    with pytest.raises(RuntimeError, match="fence wait did not signal") as caught:
        read_device_array_to_host(f32_arr)

    # Then: the helper refuses fail-closed instead of mapping un-synchronized memory.
    assert "fence wait did not signal" in str(caught.value)


def test_should_never_invoke_host_import_when_exported_graph_and_optimizer_read_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: 2a exported StableHLO bundle on local-task with host-import methods forbidden.
    manifest = export_scenario_stablehlo_bundle(SOURCE_ROOT, "2a", tmp_path / "2a")
    bundle = load_scenario_case_bundle(SOURCE_ROOT, "2a")
    cfg_bytes = bundle.configuration_bytes
    configuration = validate_configuration(
        parse_configuration(
            cfg_bytes,
            expected_byte_count=len(cfg_bytes),
            expected_sha256=hashlib.sha256(cfg_bytes).hexdigest(),
        )
    )
    input_array = _record_to_array(next(iter(_decode_pack_map(bundle.input_bytes).values())))
    target_array = _record_to_array(next(iter(_decode_pack_map(bundle.target_bytes).values())))
    phase = bundle.phases[0]
    params = {
        name: _record_to_array(rec)
        for name, rec in _decode_pack_map(phase.starting_parameters_bytes()).items()
    }
    state_records = _decode_pack_map(
        phase.read(f"{phase.phase_id}_starting_optimizer_state_tensorpack")
    )
    state_arrays = {
        name: _record_to_array(rec)
        for name, rec in state_records.items()
        if name != "optimizer_state.update_count"
    }
    freeze_bytes = phase.read(f"{phase.phase_id}_freeze_selection")
    freeze = decode_freeze_selection_json(
        configuration.model_configuration,
        freeze_bytes,
        expected_byte_count=len(freeze_bytes),
        expected_sha256=hashlib.sha256(freeze_bytes).hexdigest(),
    )
    frozen = decode_frozen_cohort_ordinals(
        freeze.update_cohort_ordinals, configuration.model_configuration
    )
    assert manifest.cohort_count is not None
    activity = np.array(
        [0 if ordinal in frozen else 1 for ordinal in range(manifest.cohort_count)],
        dtype=np.uint8,
    )

    monkeypatch.setattr(execution_target._SELECTION, "current", LOCAL_TASK_TARGET)
    _forbid_device_array_host_import(monkeypatch)
    owner = KernelExecutionOwner()
    try:
        with owner.activate():
            # When: graph forward/backward and optimizer apply both run end-to-end.
            graph = execute_exported_graph(manifest, params, input_array, target_array)
            opt = execute_exported_optimizer_step(
                manifest, params, graph.parameter_gradients, state_arrays, activity
            )
    finally:
        owner.close()

    # Then: every readback completed via HAL staging buffers with finite results.
    assert np.isfinite(graph.loss).all() and np.isfinite(graph.input_gradient).all()
    assert all(np.isfinite(item).all() for item in graph.parameter_gradients.values())
    assert all(np.isfinite(item).all() for item in opt.parameters.values())


@pytest.mark.rocm
def test_should_avoid_host_import_across_repeated_hip_reads_when_staging_read_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the physical HIP route active with DeviceArray host-import methods forbidden.
    _forbid_device_array_host_import(monkeypatch)
    left = np.full((16, 64), 1.5, dtype=np.float32)
    right = np.full((16, 64), -0.25, dtype=np.float32)
    expected_words = np.full((16, 64), 0x3FA00000, dtype=np.uint32)
    owner = KernelExecutionOwner()
    try:
        with owner.activate():
            loaded = _default_runtime().loaded_exported("hip_staging_probe", _HIP_ADD_MODULE)
            # When: repeated HIP invocations read device-resident outputs via staging.
            observed: NDArray[Any] | None = None
            for _ in range(200):
                device_output = cast(NativeDeviceArray, loaded.live_function()(left, right))
                observed = read_device_array_to_host(device_output)
    finally:
        owner.close()

    # Then: every iteration succeeded via staging buffers with exact literal fp32 words.
    assert observed is not None
    assert observed.flags.owndata and observed.flags.c_contiguous
    np.testing.assert_array_equal(observed.view(np.uint32), expected_words)
