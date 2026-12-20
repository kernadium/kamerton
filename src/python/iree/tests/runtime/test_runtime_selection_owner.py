"""Synthetic selected-device ownership controls, never a physical query or HAL run."""

import importlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from kamerton_iree.kernels.errors import KernelError
from runtime.synthetic_runtime_test_support import (
    synthetic_runtime,
    write_synthetic_rocm_version,
)

_OWNER = importlib.import_module("kamerton_iree.kernels.runtime_owner")


def _synthetic_hip_owner_fixture() -> tuple[dict[str, object], SimpleNamespace, SimpleNamespace]:
    record: dict[str, object] = {"device_id": 7, "path": "raw-PATH:Ω", "name": "raw name"}
    api, driver = synthetic_runtime(record)
    return record, api, driver


class TestRuntimeSelectionIsRetained(unittest.TestCase):
    def test_should_bind_same_query_record_when_synthetic_device_owner_is_created(self) -> None:
        # Given: a synthetic driver/query/factory and synthetic ROCm version metadata, not a GPU.
        record, api, driver = _synthetic_hip_owner_fixture()
        with tempfile.TemporaryDirectory() as directory:
            rocm_root = write_synthetic_rocm_version(Path(directory), "synthetic-rocm-0.0.0")
            with (
                patch.dict(os.environ, {"ROCM_PATH": str(rocm_root)}),
                patch.object(_OWNER, "kernel_runtime_api", return_value=api),
                patch.object(_OWNER, "compiler_api", return_value=Mock()),
            ):
                # When: the actual owner performs its existing selection and retains query bytes.
                runtime = _OWNER._IreeKernelRuntime()
        selection = runtime.selection()
        # Then: query/device selection executes exactly once with no replacement identity.
        api.get_driver.assert_called_once_with("hip")
        driver.query_available_devices.assert_called_once_with()
        driver.create_device.assert_called_once_with(7)
        self.assertIs(selection.identity, runtime.identity())
        self.assertEqual(selection.identity.rocm_version, "synthetic-rocm-0.0.0")
        self.assertEqual(json.loads(selection.selected_record_bytes), record)
        record["path"] = "later-mutation"
        self.assertEqual(
            json.loads(runtime.selection().selected_record_bytes)["path"], "raw-PATH:Ω"
        )
        runtime.close()
        with self.assertRaisesRegex(KernelError, "closed"):
            runtime.selection()

    def test_should_refuse_synthetic_hip_owner_when_selected_rocm_root_is_absent(self) -> None:
        # Given: a synthetic HIP driver whose configured ROCM_PATH directory does not exist.
        _record, api, _driver = _synthetic_hip_owner_fixture()
        with tempfile.TemporaryDirectory() as directory:
            absent_rocm = Path(directory).resolve(strict=True) / "absent-rocm"
            # When: opening the HIP device owner runs against that absent ROCm root.
            with (
                patch.dict(os.environ, {"ROCM_PATH": str(absent_rocm)}),
                patch.object(_OWNER, "kernel_runtime_api", return_value=api),
                patch.object(_OWNER, "compiler_api", return_value=Mock()),
                self.assertRaises(KernelError) as caught,
            ):
                _OWNER._IreeKernelRuntime()
        # Then: the missing deployment directory is refused with KernelError.
        self.assertIn("selected ROCm deployment directory is absent", str(caught.exception))
