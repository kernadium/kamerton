"""Synthetic selected-device ownership controls, never a physical query or HAL run."""

import importlib
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from kamerton_iree.kernels.errors import KernelError

_OWNER = importlib.import_module("kamerton_iree.kernels.runtime_owner")


class TestRuntimeSelectionIsRetained(unittest.TestCase):
    def test_should_bind_same_query_record_when_synthetic_device_owner_is_created(self) -> None:
        # Given: a synthetic driver/query/factory, not an executing SDK device.
        record = {"device_id": 7, "path": "raw-PATH:Ω", "name": "raw name"}
        driver = SimpleNamespace(
            query_available_devices=Mock(return_value=[record]),
            create_device=Mock(return_value=object()),
        )
        api = SimpleNamespace(get_driver=Mock(return_value=driver), Config=Mock())
        with (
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
        self.assertEqual(json.loads(selection.selected_record_bytes), record)
        record["path"] = "later-mutation"
        self.assertEqual(
            json.loads(runtime.selection().selected_record_bytes)["path"], "raw-PATH:Ω"
        )
        runtime.close()
        with self.assertRaisesRegex(KernelError, "closed"):
            runtime.selection()
