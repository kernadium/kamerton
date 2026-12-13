"""Exact existing Burn graph-autodiff backend references, never a backend namespace allowance."""

import re
from pathlib import PurePosixPath

from ..architecture_edges.architecture_edges_rust_metadata import expand_use_tree
from ..source_audit.source_audit_rust_lexical import mask_rust_non_code

_ROOT = PurePosixPath("src/rust/burn/src")
_AUTODIFF = "burn::backend::autodiff::"
_CHECKPOINT = _AUTODIFF + "checkpoint::"
_BASE = (
    _AUTODIFF + "Autodiff",
    _CHECKPOINT + "strategy::CheckpointStrategy",
    "burn::backend::Backend",
    "burn::backend::tensor::FloatTensor",
)
_REVERSE = (
    _AUTODIFF + "grads::Gradients",
    _AUTODIFF + "ops::Backward",
    _AUTODIFF + "ops::Ops",
    _AUTODIFF + "ops::OpsKind",
)
_DISPATCH = ("burn::backend::Dispatch", "burn::backend::Flex", "burn::backend::backend_extension")
_METADATA = ("burn::backend::TensorMetadata",)
_CHECKPOINTER = _CHECKPOINT + "base::Checkpointer"
_BINDINGS: dict[str, tuple[str, ...]] = {
    "backend.rs": ("burn::backend::Rocm", "burn::backend::Flex", "burn::backend::Autodiff"),
    "engine/cached_primitives.rs": (*_BASE, *_DISPATCH),
    "engine/cached_primitives/binary.rs": (
        *_BASE,
        *_REVERSE,
        *_METADATA,
        _CHECKPOINTER,
        _AUTODIFF + "ops::binary",
        _AUTODIFF + "ops::broadcast_shape",
    ),
    "engine/cached_primitives/unary.rs": (
        *_BASE,
        *_REVERSE,
        *_METADATA,
        _CHECKPOINTER,
        _AUTODIFF + "ops::unary",
    ),
    "engine/projection.rs": (
        *_BASE,
        *_REVERSE,
        *_DISPATCH,
        *_METADATA,
        _AUTODIFF + "ops::binary",
        "burn::backend::ops::FloatTensorOps",
        *(
            f"burn::backend::ir::{name}"
            for name in (
                "CustomOpIr",
                "HandleContainer",
                "OperationIr",
                "OperationOutput",
                "TensorIr",
            )
        ),
    ),
    "engine/projection/adjoint.rs": (_CHECKPOINTER,),
    "engine/projection/bfloat16_route.rs": ("burn::backend::cubecl::dtype_to_storage_type",),
    "engine/projection/bfloat16_route/when_simple_unit_is_selected_tests.rs": (
        "burn::backend::ops::FloatTensorOps",
    ),
    "engine/swiglu.rs": (*_BASE, *_REVERSE, *_DISPATCH, *_METADATA, _AUTODIFF + "ops::binary"),
    "engine/swiglu/adjoint.rs": (_CHECKPOINTER,),
}
_USE = re.compile(r"\buse\s+([^;]+);")
_REFERENCE = re.compile(r"\bburn\s*::\s*[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*")


def exact_burn_backend_lines(relative: PurePosixPath, source: str) -> frozenset[int]:
    """Return only lines whose non-tensor references are exact owned graph mechanism bindings."""

    if not relative.is_relative_to(_ROOT):
        return frozenset()
    permitted = _BINDINGS.get(relative.relative_to(_ROOT).as_posix(), ())
    masked = mask_rust_non_code(source)
    observations: dict[int, list[bool]] = {}
    uses = tuple(_USE.finditer(masked))
    for match in uses:
        imports = tuple(
            leaf.partition(" as ")[0]
            for leaf in expand_use_tree(match[1])
            if leaf.startswith("burn::") and not leaf.startswith("burn::tensor::")
        )
        if imports:
            line = masked.count("\n", 0, match.start()) + 1
            observations.setdefault(line, []).append(all(name in permitted for name in imports))
    for match in _REFERENCE.finditer(masked):
        if any(item.start() <= match.start() < item.end() for item in uses):
            continue
        name = re.sub(r"\s+", "", match[0])
        if name.startswith("burn::tensor::"):
            continue
        line = masked.count("\n", 0, match.start()) + 1
        observations.setdefault(line, []).append(name in permitted)
    return frozenset(line for line, allowed in observations.items() if all(allowed))
