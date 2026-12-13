"""Physical check that GPU autotuning runs, saves its choices and reuses them.

This test compiles the real JAX graph with XLA's own autotuning default, through the
per-machine choice cache, in two fresh processes, verifying that autotuning selects available
kernels, saves its choices, and reproduces identical outputs when reused. It is a physical
check, not tolerance, accuracy or timing evidence.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from engine.graph_test_support import require_rocm_anchor

_TUNED_GRAPH_CAPTURE = """
import json
import os
import sys
from dataclasses import replace

import jax
import numpy as np
from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID, ConfigurationRecord, ExecutionConfiguration, ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_jax._internal import autotune_policy, autotune_runtime, jax_backend
from kamerton_jax.engine import backward_with_jax_grad, forward
from engine.graph_test_support import (
    independently_rounded_bfloat16_input, initialize_graph_for_test,
)

autotune_policy.require_tuning_on(os.environ)
anchor = jax_backend.admit_host_array(np.empty((1,), dtype=np.float32))
assert jax_backend.is_rocm_device(anchor), 'physical ROCm route is required'
autotune_runtime.prepare_gpu_array(jax_backend.logical_array(anchor), jax.config)
observation = autotune_runtime.observation()
assert observation.namespace is not None, f'choice cache not selected: {observation.reason}'
compute_dtype = sys.argv[1]
width = 64
configuration = ConfigurationRecord(
    contract_id=CONFIGURATION_CONTRACT_ID,
    model_configuration=ModelConfiguration(
        input_width=width, model_width=width, intermediate_width=2 * width, block_count=2,
        output_width=width, output_bias=True, rms_epsilon=1.0e-5,
    ),
    workload_configuration=WorkloadConfiguration(
        batch_size=width, loss_identity='mean_squared_error'
    ),
    optimizer_configuration=None,
    execution_configuration=ExecutionConfiguration(
        engine_id='python_jax', backend_id='gpu_jax', provider_id='project_owned_jax',
        configuration_id='graph_test', target_id='gpu', device_id='hip_gpu0',
        master_dtype='fp32', compute_dtype=compute_dtype, accumulation_dtype='fp32',
        storage_dtype=compute_dtype, materialization_permission='none',
    ),
)
registry = initialize_graph_for_test(configuration, anchor)
values = np.linspace(-1.0, 1.0, width * width, dtype=np.float32).reshape(width, width)
source = independently_rounded_bfloat16_input(values) if compute_dtype == 'bf16' else values
batch = jax_backend.admit_host_array_on_device(source, anchor)
target = jax_backend.admit_host_array_on_device(np.flip(values, axis=1).copy(), anchor)
produced = forward(configuration, registry, batch, batch_identity='autotune-choices')
result = backward_with_jax_grad(configuration, registry, produced, target)
records = []
for view in (result.loss, result.input_gradient,
             *(entry.tensor_view for entry in result.gradient_registry)):
    value = np.asarray(jax_backend.copy_to_host(view))
    assert np.isfinite(value).all()
    records.append([str(value.dtype), list(value.shape), value.tobytes(order='C').hex()])
autotune_runtime.retain_observation()
print(json.dumps(
    {
        'records': records,
        'choices': autotune_policy.choice_inventory(observation.namespace),
        'namespace': str(observation.namespace),
    },
    separators=(',', ':'),
))
"""


@pytest.mark.rocm
@pytest.mark.parametrize(
    "compute_dtype",
    (pytest.param("fp32", id="fp32-product"), pytest.param("bf16", id="bf16-product")),
)
def test_should_reuse_saved_choices_with_identical_bits_when_a_second_process_compiles(
    compute_dtype: str,
    tmp_path: Path,
) -> None:
    # Given: the selected ROCm device, XLA's native autotuning default and one private cache
    require_rocm_anchor()
    family = Path(__file__).resolve().parents[2]
    repository = family.parents[2]
    environment = dict(os.environ)
    environment["KAMERTON_TUNING_STORE"] = str(tmp_path / "tuning-store")
    environment["PYTHONPATH"] = os.pathsep.join(
        str(path)
        for path in (
            family,
            family / "tests",
            family / "src",
            family.parent / "shared" / "src",
            repository / "canonical-reference" / "src",
        )
    )

    # When: two fresh processes compile and run the same graph, the second after the first
    # has saved its choices
    try:
        observations = tuple(
            json.loads(
                subprocess.run(
                    [sys.executable, "-c", _TUNED_GRAPH_CAPTURE, compute_dtype],
                    cwd=family,
                    env=environment,
                    capture_output=True,
                    check=True,
                    timeout=600,
                ).stdout
            )
            for _process in range(2)
        )
    except subprocess.CalledProcessError as error:
        pytest.fail(error.stderr.decode("utf-8", errors="replace"))

    # Then: tuning ran and saved choices, the second process added none, and every word matches
    first, second = observations
    assert first["choices"], "autotuning saved no choice entries"
    assert second["namespace"] == first["namespace"]
    assert second["choices"] == first["choices"]
    assert second["records"] == first["records"]
