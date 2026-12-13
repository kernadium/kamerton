"""Launch-path XLA GPU allocator default and caller-override tests for python_jax."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping

import pytest

_MEMORY_ENV_KEYS = (
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "XLA_CLIENT_MEM_FRACTION",
)


def _probe_import_environment(
    overrides: Mapping[str, str],
) -> tuple[dict[str, str | None], dict[str, object]]:
    """Run a fresh CPU-only child process importing kamerton_jax.runner and jaxlib options."""
    child_env = {key: value for key, value in os.environ.items() if key not in _MEMORY_ENV_KEYS}
    child_env["JAX_PLATFORMS"] = "cpu"
    child_env["CUDA_VISIBLE_DEVICES"] = ""
    child_env["HIP_VISIBLE_DEVICES"] = ""
    child_env["ROCR_VISIBLE_DEVICES"] = ""
    child_env["GPU_DEVICE_ORDINAL"] = ""
    child_env.update(overrides)
    probe = (
        "import json, os; "
        "import kamerton_jax.runner; "
        "import jaxlib.xla_client as xc; "
        "env = {k: os.environ.get(k) for k in "
        "('XLA_PYTHON_CLIENT_PREALLOCATE', 'XLA_PYTHON_CLIENT_MEM_FRACTION', "
        "'XLA_CLIENT_MEM_FRACTION')}; "
        "opts = xc.generate_pjrt_gpu_plugin_options(); "
        "print(json.dumps({'env': env, 'opts': opts}))"
    )
    completed = subprocess.run(
        [sys.executable, "-W", "error", "-c", probe],
        env=child_env,
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    payload = json.loads(completed.stdout)
    return payload["env"], payload["opts"]


def test_should_apply_xla_defaults_when_kamerton_jax_imports_in_fresh_process() -> None:
    # Given: a fresh child process with all XLA GPU memory environment variables unset.
    # When: the python_jax runner package is imported on its ordinary launch path.
    observed_env, observed_opts = _probe_import_environment({})
    # Then: preallocation defaults off and the fraction caps at 0.25 in both env and PJRT options.
    assert observed_env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert observed_env["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.25"
    assert observed_env["XLA_CLIENT_MEM_FRACTION"] is None
    assert observed_opts["preallocate"] is False
    assert observed_opts["memory_fraction"] == 0.25


@pytest.mark.parametrize(
    ("overrides", "expected_preallocate", "expected_fraction", "expect_python_client_fraction"),
    [
        pytest.param(
            {"XLA_PYTHON_CLIENT_PREALLOCATE": "true", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.5"},
            True,
            0.5,
            "0.5",
            id="xla-python-client-overrides",
        ),
        pytest.param(
            {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "XLA_CLIENT_MEM_FRACTION": "0.4"},
            False,
            0.4,
            None,
            id="xla-client-mem-fraction-override",
        ),
    ],
)
def test_should_preserve_caller_overrides_when_xla_memory_vars_are_preset(
    overrides: dict[str, str],
    expected_preallocate: bool,
    expected_fraction: float,
    expect_python_client_fraction: str | None,
) -> None:
    # Given: a fresh child process whose caller explicitly configured XLA memory settings.
    # When: the python_jax runner package is imported on its ordinary launch path.
    observed_env, observed_opts = _probe_import_environment(overrides)
    # Then: caller settings survive verbatim without introducing conflicting fraction keys.
    assert observed_env["XLA_PYTHON_CLIENT_MEM_FRACTION"] == expect_python_client_fraction
    assert observed_opts["preallocate"] is expected_preallocate
    assert observed_opts["memory_fraction"] == expected_fraction


def test_should_fill_only_missing_preallocate_when_fraction_override_is_preset() -> None:
    # Given: a fresh child process with only XLA_CLIENT_MEM_FRACTION preset and preallocate unset.
    # When: the python_jax runner package is imported on its ordinary launch path.
    observed_env, observed_opts = _probe_import_environment({"XLA_CLIENT_MEM_FRACTION": "0.35"})
    # Then: preallocate defaults off while the preset client fraction survives without duplication.
    assert observed_env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert observed_env["XLA_PYTHON_CLIENT_MEM_FRACTION"] is None
    assert observed_env["XLA_CLIENT_MEM_FRACTION"] == "0.35"
    assert observed_opts["preallocate"] is False
    assert observed_opts["memory_fraction"] == 0.35
