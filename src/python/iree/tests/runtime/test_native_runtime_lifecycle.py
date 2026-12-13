"""Existing host lifetime sentinels exercise real close code, not physical execution."""

from __future__ import annotations

import importlib
import threading
import unittest
from unittest.mock import patch

from kamerton_iree.kernels.errors import KernelError, KernelErrorCode
from kamerton_iree.kernels.execution_target import HIP_TARGET
from kamerton_iree.kernels.runtime_owner import (
    _IreeKernelRuntime,
    _LoadedKernel,
    _shutdown_default_runtime,
)


class _LifetimeProbe:
    def __init__(self, events: list[str], name: str) -> None:
        self._events = events
        self._name = name

    def __del__(self) -> None:
        self._events.append(self._name)


def _empty_owner() -> _IreeKernelRuntime:
    """Construct only the original close fixture fields, never native factories."""
    runtime = object.__new__(_IreeKernelRuntime)
    runtime.target = HIP_TARGET
    runtime._lock = threading.Lock()
    runtime._closed = False
    runtime._config = None
    runtime._exported_modules = {}
    return runtime


def _loaded_probe(events: list[str], suffix: str) -> _LoadedKernel:
    """Sentinels prove release ordering only; they cannot be borrowed or invoked."""
    return _LoadedKernel(
        _LifetimeProbe(events, "context_and_module_" + suffix),  # type: ignore[arg-type]  # negative control: host-only destructor sentinel, not native context
        _LifetimeProbe(events, "function_" + suffix),  # type: ignore[arg-type]  # negative control: host-only destructor sentinel, never invoked
        suffix,
        suffix,
        b"lifetime-only-synthetic-module",
    )


class TestNativeRuntimeLifecycle(unittest.TestCase):
    def test_should_close_owners_in_dependency_order_once_when_shutdown_repeats(self) -> None:
        # Given: the original two loaded-owner sentinels and configuration sentinel.
        events: list[str] = []
        runtime = _empty_owner()
        runtime._config = _LifetimeProbe(events, "config_and_device")  # type: ignore[assignment]  # negative control: host-only destructor sentinel, not native config
        runtime._exported_modules = {
            ("a", "main", (), "a"): _loaded_probe(events, "a"),
            ("b", "main", (), "b"): _loaded_probe(events, "b"),
        }
        retained_owners = tuple(runtime._exported_modules.values())
        reusable_runtime = _empty_owner()
        runtime_owner_module = importlib.import_module("kamerton_iree.kernels.runtime_owner")

        # When: reusable close runs before the repeated process-exit safety net.
        with (
            patch.object(runtime_owner_module, "_DEFAULT_RUNTIME", [runtime]),
            patch.object(runtime_owner_module, "_DEFAULT_RUNTIME_CLOSED", threading.Event()),
        ):
            reusable_runtime.close()
            _shutdown_default_runtime()
            _shutdown_default_runtime()
            self.assertEqual(vars(runtime_owner_module)["_DEFAULT_RUNTIME"], [])

        # Then: callables precede contexts/modules, and configuration/device is last.
        self.assertEqual(
            events,
            [
                "function_a",
                "function_b",
                "context_and_module_a",
                "context_and_module_b",
                "config_and_device",
            ],
        )
        self.assertTrue(reusable_runtime._closed)
        self.assertTrue(runtime._closed)
        self.assertTrue(
            all(owner.function is None and owner.context is None for owner in retained_owners)
        )
        for owner in retained_owners:
            with self.assertRaisesRegex(RuntimeError, "loaded function is closed"):
                owner.live_function()
        with self.assertRaises(KernelError) as caught:
            runtime.identity()
        self.assertIs(caught.exception.code, KernelErrorCode.RUNTIME_FAILURE)
        with self.assertRaises(KernelError) as caught:
            runtime.loaded_exported("closed", "module {}")
        self.assertIs(caught.exception.code, KernelErrorCode.RUNTIME_FAILURE)


if __name__ == "__main__":
    unittest.main()
