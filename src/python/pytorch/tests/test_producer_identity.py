import hashlib
import importlib.metadata
from typing import cast

import pytest
import torch
from kamerton_python_shared.source_identity import _implementation_source_owner

from kamerton_pytorch.capability.producer import producer_facts
from kamerton_pytorch.package_build import SOURCE_ROOTS, source_checkout


def test_should_identify_the_eager_comparator_without_claiming_a_ranked_engine() -> None:
    # Given: the retained lock belongs to this checkout, not to a caller-supplied producer.
    lock = "requirements/python_triton-rocm-runtime.lock.txt"
    checksum = hashlib.sha256((source_checkout() / lock).read_bytes()).hexdigest()
    # When: the actual imported application authenticates itself.
    observed = producer_facts().producer
    # Then: native Torch and HIP agree with installed metadata; no compiled application is claimed.
    assert observed["implementation"] == {
        "projection_id": "python",
        "family_id": "python_pytorch",
        "engine_id": None,
        "registered": False,
    }
    versions = {
        row["name"]: row["version"] for row in cast(list[dict[str, str]], observed["toolchain"])
    }
    assert versions["torch"] == str(torch.__version__) == importlib.metadata.version("torch")
    assert versions["HIP"] == torch.version.hip and versions["HIP"]
    assert observed["dependency_locks"] == {
        "files": [{"path": lock, "sha256": checksum}],
        "absence_reason": None,
    }
    assert cast(dict[str, object], observed["source"])["roots"] == sorted(SOURCE_ROOTS)
    assert observed["build_artifacts"] == {
        "files": [],
        "absence_reason": "Eager PyTorch uses installed operations; no application build artifact.",
    }


@pytest.mark.parametrize(
    ("owner", "changes"),
    [
        ("python_pytorch", {"registered": True}),
        ("python_pytorch", {"registered": 0}),
        ("python_pytorch", {"engine_id": "python_pytorch"}),
        ("python_pytorch", {"family_id": "python_triton"}),
        ("python_triton", {}),
    ],
)
def test_should_reject_a_relabelled_comparator(owner: str, changes: dict[str, object]) -> None:
    # Given: a record claims the wrong registration or tries to borrow a ranked package.
    implementation = {
        "projection_id": "python",
        "family_id": owner,
        "engine_id": None,
        "registered": False,
        **changes,
    }
    # When: resolving which committed inputs the comparator may authenticate.
    # Then: the unranked path never admits the substituted registration.
    with pytest.raises(RuntimeError, match="not the declared comparison anchor"):
        _implementation_source_owner(source_checkout(), implementation, owner)


def test_should_refuse_a_version_substituted_for_the_loaded_framework(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the executing package reports a version different from its installed wheel.
    monkeypatch.setattr(torch, "__version__", "unrelated")
    # When: the real producer records its toolchain.
    # Then: no runtime identity is returned for that installation.
    with pytest.raises(RuntimeError, match="must match its ROCm provider"):
        producer_facts()
