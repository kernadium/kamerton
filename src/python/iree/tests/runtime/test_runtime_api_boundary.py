"""API-shape units only: synthetic classes are never native objects or numerical evidence."""

import importlib
import inspect
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from conftest import pytest_pycollect_makemodule
from numpy.typing import NDArray

from kamerton_iree._internal.iree_compiler_api import compiler_api
from kamerton_iree._internal.iree_hal_api import _admit_staging_read_api
from kamerton_iree._internal.iree_runtime_api import (
    _admit_kernel_runtime_api,
    _admit_metadata_runtime_api,
    _admit_runtime_api,
    runtime_api,
)

pytestmark = pytest.mark.usefixtures("refuse_iree_sdk_imports")


@pytest.mark.parametrize(
    "import_route",
    (
        pytest.param("statement", id="builtin-import"),
        pytest.param("module", id="importlib-module"),
        pytest.param("runtime-api", id="production-runtime-api"),
    ),
)
def test_should_refuse_sdk_import_attempts_when_the_module_is_already_loaded(
    import_route: str,
) -> None:
    # Given: an earlier test loaded an SDK module; the host guard must not erase it.
    prior_module = sys.modules.get("iree.runtime", ModuleType("iree.runtime"))

    def _attempt_import() -> object:
        if import_route == "statement":
            return __import__("iree.runtime")
        if import_route == "module":
            return importlib.import_module("iree.runtime")
        return runtime_api()

    with patch.dict(sys.modules, {"iree.runtime": prior_module}):
        # When: a host-only operation attempts to import that same cached SDK binding.
        with pytest.raises(AssertionError, match="host-only operation attempted SDK import"):
            _attempt_import()
        # Then: the attempted SDK dependency is caught even though global absence is false.
        assert sys.modules["iree.runtime"] is prior_module


def test_should_refuse_sdk_import_when_a_host_module_is_collected(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    # Given: an opted-in module attempts a top-level import of an already-cached SDK.
    module_path: Path = tmp_path / "test_host_collection_negative.py"
    module_path.write_text(
        'import pytest\npytestmark = pytest.mark.usefixtures("refuse_iree_sdk_imports")\n'
        "import iree.runtime\n",
        encoding="utf-8",
    )
    prior_module = sys.modules.get("iree.runtime", ModuleType("iree.runtime"))
    with patch.dict(sys.modules, {"iree.runtime": prior_module}):
        collector = pytest_pycollect_makemodule(module_path, request.session)
        assert collector is not None
        load_module: Callable[[], ModuleType] = collector._getobj
        # When: the actual pytest module collector executes that module's top-level code.
        with pytest.raises(AssertionError, match="host-only operation attempted SDK import"):
            load_module()
        # Then: collection refuses the SDK dependency without deleting the cached binding.
        assert sys.modules["iree.runtime"] is prior_module


class _UnexecutedArray:
    @property
    def dtype(self) -> np.dtype[np.float32]:
        raise AssertionError("API admission must not construct/read an array")

    @property
    def shape(self) -> tuple[int, ...]:
        raise AssertionError("API admission must not construct/read an array")

    def to_host(self) -> NDArray[np.float32]:
        raise AssertionError("API admission must never transfer storage")


class _UnexecutedDevice:
    pass


def _modules(*, implicit_transfer: bool = False) -> tuple[ModuleType, ModuleType, ModuleType, Mock]:
    # Intentional API-shape surrogate, NOT a stand-in for any positive engine execution.
    _UnexecutedArray.__module__ = "iree.runtime.array_interop"
    parameters = [
        inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for name in ("device", "a", "dtype")
    ]
    parameters.extend(
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=value)
        for name, value in (
            ("implicit_host_transfer", implicit_transfer),
            ("memory_type", 1),
            ("allowed_usage", 1),
            ("element_type", None),
        )
    )
    upload = Mock(__signature__=inspect.Signature(parameters))
    runtime, array_interop, binding = (
        ModuleType("iree.runtime"),
        ModuleType("iree.runtime.array_interop"),
        ModuleType("iree.runtime._binding"),
    )
    vars(runtime)["DeviceArray"] = vars(array_interop)["DeviceArray"] = _UnexecutedArray
    vars(runtime)["HalDevice"] = vars(binding)["HalDevice"] = _UnexecutedDevice
    vars(runtime)["asdevicearray"] = vars(array_interop)["asdevicearray"] = upload
    return runtime, array_interop, binding, upload


def test_should_keep_exact_borrowed_api_when_api_shape_is_admitted() -> None:
    # Given: a synthetic API export shape whose objects must never execute.
    runtime, interop, binding, upload = _modules()
    # When: only the small external API shape boundary is inspected.
    result = _admit_runtime_api(runtime, interop, binding)
    # Then: no replacement array/device/function or native context is constructed.
    assert result.device_array_type is runtime.DeviceArray and result.upload is upload
    upload.assert_not_called()


@pytest.mark.parametrize(
    "fault",
    (
        pytest.param("none", id="unchanged"),
        pytest.param("fence", id="foreign-fence"),
        pytest.param("create_at", id="missing-create-at"),
        pytest.param("queue_copy", id="missing-queue-copy"),
        pytest.param("memory_flag", id="missing-memory-flag"),
        pytest.param("usage_flag", id="missing-usage-flag"),
    ),
)
def test_should_authenticate_staging_read_hal_exports_when_readback_boundary_is_checked(
    fault: str,
) -> None:
    # Given: synthetic HAL staging-read exports whose callables must never execute here.
    runtime, binding = ModuleType("iree.runtime"), ModuleType("iree.runtime._binding")
    create_at, wait, queue_copy, create_semaphore = Mock(), Mock(), Mock(), Mock()

    class UnexecutedFence:
        create_at: Mock | None
        wait: Mock | None

    class UnexecutedDevice:
        queue_copy: Mock | None
        create_semaphore: Mock | None

    UnexecutedFence.create_at = create_at
    UnexecutedFence.wait = wait
    UnexecutedDevice.queue_copy = queue_copy
    UnexecutedDevice.create_semaphore = create_semaphore
    vars(runtime).update(
        HalFence=UnexecutedFence,
        HalDevice=UnexecutedDevice,
        MemoryType=SimpleNamespace(HOST_VISIBLE=1, HOST_LOCAL=2, DEVICE_VISIBLE=4),
        BufferUsage=SimpleNamespace(TRANSFER_TARGET=8, MAPPING_SCOPED=16),
    )
    vars(binding).update(HalFence=UnexecutedFence, HalDevice=UnexecutedDevice)
    if fault == "fence":
        vars(binding)["HalFence"] = object
    elif fault == "create_at":
        UnexecutedFence.create_at = None
    elif fault == "queue_copy":
        UnexecutedDevice.queue_copy = None
    elif fault == "memory_flag":
        runtime.MemoryType.DEVICE_VISIBLE = object()
    elif fault == "usage_flag":
        del runtime.BufferUsage.TRANSFER_TARGET

    # When: staging-read HAL export admission validates identities, callables, and flags.
    if fault == "none":
        observed = _admit_staging_read_api(runtime, binding)
        assert observed is runtime
    else:
        with pytest.raises(RuntimeError, match="staging-read"):
            _admit_staging_read_api(runtime, binding)

    # Then: admission executes zero native HAL operations.
    create_at.assert_not_called()
    wait.assert_not_called()
    queue_copy.assert_not_called()
    create_semaphore.assert_not_called()


@pytest.mark.parametrize(
    "fault",
    (
        pytest.param("none", id="unchanged-exports"),
        pytest.param("element", id="noninteger-element"),
        pytest.param("memory", id="missing-memory"),
        pytest.param("usage", id="missing-usage"),
    ),
)
def test_should_authenticate_selected_metadata_api_when_metadata_api_is_checked(fault: str) -> None:
    # Given: synthetic export shapes only, never native arrays, buffers or execution.
    runtime = ModuleType("iree.runtime")
    vars(runtime).update(
        HalElementType=SimpleNamespace(FLOAT_32=1, BFLOAT_16=2, UINT_8=3, UINT_32=4),
        MemoryType=SimpleNamespace(DEVICE_LOCAL=4),
        BufferUsage=SimpleNamespace(DISPATCH_STORAGE=8),
    )
    if fault == "element":
        runtime.HalElementType.BFLOAT_16 = object()
    elif fault == "memory":
        del runtime.MemoryType.DEVICE_LOCAL
    elif fault == "usage":
        del runtime.BufferUsage.DISPATCH_STORAGE
    # When: integer-convertible export shape is inspected, without a device factory.
    if fault == "none":
        result = _admit_metadata_runtime_api(runtime)
    else:
        with pytest.raises(RuntimeError, match="metadata exports"):
            _admit_metadata_runtime_api(runtime)
    # Then: admitted objects are not wrapped; any missing/unusable field fails closed.
    assert fault != "none" or result is runtime


@pytest.mark.parametrize(
    "fault",
    (
        pytest.param("class_identity", id="class_identity"),
        pytest.param("signature", id="signature"),
        pytest.param("transfer", id="transfer"),
    ),
)
def test_should_refuse_changed_external_api_when_export_shape_differs(fault: str) -> None:
    # Given: one changed vendor API shape, without importing the vendor itself.
    runtime, interop, binding, upload = _modules(implicit_transfer=fault == "transfer")
    if fault == "class_identity":
        vars(runtime)["DeviceArray"] = object
    elif fault == "signature":
        upload.__signature__ = inspect.Signature()
    # When: the exact API exports/signature/default are checked.
    with pytest.raises(RuntimeError, match="pinned IREE"):
        _admit_runtime_api(runtime, interop, binding)
    # Then: failure cannot call an upload or open a native runtime.
    upload.assert_not_called()


def test_should_refuse_wrong_runtime_pin_when_borrowing_is_requested() -> None:
    # Given: an unselected version; no native importer may be reached.
    owner = "kamerton_iree._internal.iree_runtime_api"
    with (
        patch(owner + ".version", return_value="unselected"),
        patch("builtins.__import__", wraps=__import__) as importer,
    ):
        # When: runtime borrowing is requested through the actual boundary.
        with pytest.raises(RuntimeError, match="exact version"):
            runtime_api()
        # Then: version refusal precedes all native module imports.
        assert not any(call.args[0].startswith("iree") for call in importer.call_args_list)


@pytest.mark.parametrize(
    "fault",
    (
        pytest.param("none", id="unchanged"),
        pytest.param("driver", id="missing-driver"),
        pytest.param("config", id="missing-config"),
        pytest.param("context", id="missing-context"),
        pytest.param("vm_module", id="missing-vm-module"),
    ),
)
def test_should_authenticate_selected_kernel_api_when_kernel_api_shape_is_checked(
    fault: str,
) -> None:
    # Given: unexecuted synthetic factory exports, never a native device/context.
    runtime = ModuleType("iree.runtime")
    driver = Mock()
    copy = Mock()
    module = type("UnexecutedVmModule", (), {"copy_buffer": staticmethod(copy)})
    vars(runtime).update(
        get_driver=driver,
        Config=_UnexecutedDevice,
        SystemContext=_UnexecutedDevice,
        VmModule=module,
    )
    if fault != "none":
        name = {
            "driver": "get_driver",
            "config": "Config",
            "context": "SystemContext",
            "vm_module": "VmModule",
        }[fault]
        vars(runtime)[name] = None
    # When: only actual export-shape admission runs.
    if fault == "none":
        result = _admit_kernel_runtime_api(runtime)
        assert result is runtime and result.VmModule is module
    else:
        with pytest.raises(RuntimeError, match="factory exports"):
            _admit_kernel_runtime_api(runtime)
    # Then: no native factory/driver/copy function is called.
    driver.assert_not_called()
    copy.assert_not_called()


@pytest.mark.parametrize(
    "fault",
    (pytest.param("version", id="wrong-pin"), pytest.param("callable", id="missing-compiler")),
)
def test_should_refuse_before_compile_when_selected_compiler_api_is_foreign(fault: str) -> None:
    # Given: a changed selected version or a missing actual external compile function.
    owner = "kamerton_iree._internal.iree_compiler_api"
    module = ModuleType("iree.compiler")
    package = ModuleType("iree")
    package.__dict__["compiler"] = module
    with (
        patch(
            owner + ".version",
            return_value="unselected" if fault == "version" else "3.14.0",
        ),
        patch("builtins.__import__", return_value=package) as importer,
    ):
        # When: actual compiler admission checks the pin and borrowed callable.
        with pytest.raises(RuntimeError):
            compiler_api()
        # Then: pin refusal precedes import and no compile/kernel can execute.
        if fault == "version":
            assert not any(call.args[0].startswith("iree") for call in importer.call_args_list)
        else:
            assert sum(call.args[0] == "iree.compiler" for call in importer.call_args_list) == 1
