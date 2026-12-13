"""Physical repeatability assessment; not tolerance or scenario accuracy evidence."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from engine.graph_test_support import require_rocm_anchor

_GRAPH_CAPTURE = """
import json
import sys
import numpy as np
from kamerton_jax._internal import jax_backend
from kamerton_jax.engine import (
    forward, backward_with_jax_grad,
)
from kamerton_jax.engine.cache.activation_cache import _retained_views
from engine.graph_test_support import (
    graph_configuration, graph_input, graph_target, initialize_graph_for_test,
)

anchor = jax_backend.admit_host_array(np.empty((1,), dtype=np.float32))
assert jax_backend.is_rocm_device(anchor), 'physical ROCm route is required'
configuration = graph_configuration(output_bias=True, compute_dtype=sys.argv[2])
registry = initialize_graph_for_test(configuration, anchor)
produced = forward(configuration, registry, graph_input(anchor), batch_identity='repeatability')
retained = _retained_views(produced.activation_cache)
assert sys.argv[1] == 'jax_grad'
target = graph_target('mean_squared_error', anchor)
result = backward_with_jax_grad(configuration, registry, produced, target)
views = (*retained, result.loss, result.input_gradient,
         *(entry.tensor_view for entry in result.gradient_registry))
records = []
for view in views:
    value = np.asarray(jax_backend.copy_to_host(view))
    assert np.isfinite(value).all()
    records.append([str(value.dtype), list(value.shape), value.tobytes(order='C').hex()])
print(json.dumps(records, separators=(',', ':')))
"""


@pytest.mark.rocm
@pytest.mark.parametrize(
    "compute_dtype",
    (pytest.param("fp32", id="fp32-product"), pytest.param("bf16", id="bf16-product")),
)
@pytest.mark.parametrize(
    "configuration_id",
    (pytest.param("jax_grad", id="jax-grad"),),
)
def test_should_repeat_exact_bits_when_product_graph_is_compiled_in_separate_processes(
    configuration_id: str,
    compute_dtype: str,
) -> None:
    # Given: either actual product graph; unavailable ROCm is a counted lane skip.
    require_rocm_anchor()
    family = Path(__file__).resolve().parents[2]
    repository = family.parents[2]
    environment = dict(os.environ)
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
    # When: two fresh native processes independently compile and execute the same exact graph.
    try:
        observations = tuple(
            subprocess.run(
                [sys.executable, "-c", _GRAPH_CAPTURE, configuration_id, compute_dtype],
                cwd=family,
                env=environment,
                capture_output=True,
                check=True,
                timeout=120,
            ).stdout
            for _process in range(2)
        )
    except subprocess.CalledProcessError as error:
        pytest.fail(error.stderr.decode("utf-8", errors="replace"))
    # Then: every retained/result word matches, without a tolerance or same-process cache reuse.
    assert observations[0].startswith(b"[")
    assert observations[0] == observations[1]
