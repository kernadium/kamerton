"""Bind the eager comparator to the imported source, runtime and committed provider lock."""

import torch
from kamerton_python_shared.producer_records.torch_runtime import (
    interpreted_torch_parts,
    observed_torch_toolchain,
)
from kamerton_python_shared.runner.record_projection import ProducerFactsFields
from kamerton_python_shared.source_identity import (
    ProducerFactsCollector,
    ProducerSourceBindings,
    committed_sources,
    git_output,
)

from ..package_build import SOURCE_ROOTS, source_checkout

_ANCHOR = "python_pytorch"
_RUNTIME_LOCK = "requirements/python_triton-rocm-runtime.lock.txt"
_BINDINGS = ProducerSourceBindings("kamerton_pytorch", SOURCE_ROOTS, (_RUNTIME_LOCK,), _ANCHOR)


def _native_parts(payloads: dict[str, bytes]) -> dict[str, object]:
    return interpreted_torch_parts(
        _ANCHOR,
        registered=False,
        toolchain=observed_torch_toolchain(str(torch.__version__), torch.version.hip),
        committed_locks=payloads,
        build_absence_reason=(
            "Eager PyTorch uses installed operations; no application build artifact."
        ),
    )


def producer_facts() -> ProducerFactsFields:
    collector = ProducerFactsCollector(
        _BINDINGS.require_import_roots,
        _BINDINGS.paths,
        committed_sources,
        git_output,
        _native_parts,
        ProducerFactsFields,
        _BINDINGS.lock_paths,
    )
    return collector.collect(source_checkout(), SOURCE_ROOTS, comparison_anchor=_ANCHOR)
