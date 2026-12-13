"""Shared construction helpers for focused generation-authority tests."""

import sys
from pathlib import Path
from typing import Any, cast

import rfc8785
from pytest import MonkeyPatch

import kamerton_canonical.runner.suite.suite_authority as authority_module
from kamerton_canonical.runner.protocol.artifact_identity import (
    PRE_GOLDEN_DECISION_IDS,
    GenerationIdentity,
)
from kamerton_canonical.runner.protocol.consumed_versions import (
    SOURCE_VERSION_PATH,
    current_consumed_versions,
)
from kamerton_canonical.runner.suite.generation_source import (
    CommittedGenerationSource,
    generation_source_payloads,
)
from kamerton_canonical.runner.suite.suite_authority import (
    GENERATOR_ID,
    GenerationProducer,
    RuntimeAttestationArtifact,
    build_generation_identity,
    encode_runtime_attestation,
)

REFERENCE_REVISION = "1" * 40


def install_in_memory_committed_source(monkeypatch: MonkeyPatch) -> None:
    """Keep authority-unit tests focused; Git byte provenance has dedicated tests."""

    def capture(
        *,
        source_root: Path,
        supplied_revision: str | None,
        source_paths: tuple[str, ...],
    ) -> CommittedGenerationSource:
        revision = REFERENCE_REVISION if supplied_revision is None else supplied_revision
        return CommittedGenerationSource(
            revision,
            generation_source_payloads(source_root, source_paths),
            REFERENCE_REVISION,
        )

    monkeypatch.setattr(authority_module, "committed_generation_source", capture)


def build_test_generation_identity(
    *,
    source_root: Path,
    reference_revision: str | None = REFERENCE_REVISION,
    runtime_attestation_payload: bytes,
    executing_source_root: Path | None = None,
) -> GenerationIdentity:
    """Build one suite identity from explicit test-owned source and attestation bytes."""

    return build_generation_identity(
        source_root=source_root,
        reference_revision=reference_revision,
        runtime_attestation_payload=runtime_attestation_payload,
        producer=GenerationProducer(
            generator_id=GENERATOR_ID,
            executing_source_root=(
                source_root if executing_source_root is None else executing_source_root
            ),
        ),
    )


def runtime_artifact() -> RuntimeAttestationArtifact:
    """Return one internally consistent retained-runtime fixture."""

    environment: dict[str, object] = {
        "ATEN_CPU_CAPABILITY": None,
        "DNNL_MAX_CPU_ISA": None,
        "GLIBC_TUNABLES": None,
        "NPY_DISABLE_CPU_FEATURES": "X86_V4",
        "OPENBLAS_CORETYPE": "Haswell",
        "OPENBLAS_L2_SIZE": "2048",
        "OPENBLAS_NUM_THREADS": "1",
    }
    openblas: dict[str, object] = {
        "build_configuration": (
            "OpenBLAS 0.3.34.237.2  USE64BITINT DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=64"
        ),
        "provider": "scipy-openblas",
        "version": "0.3.34.237.2",
    }
    unavailable = {
        "resolution": "not_applicable_consumer_not_loaded",
        "value": None,
    }
    resolved: dict[str, object] = {
        "controls": {
            "ATEN_CPU_CAPABILITY": unavailable,
            "DNNL_MAX_CPU_ISA": unavailable,
            "GLIBC_TUNABLES": {
                "resolution": "unobservable_no_current_process_query",
                "value": {"active_hwcaps": None, "glibc_version": "2.39"},
            },
            "NPY_DISABLE_CPU_FEATURES": {
                "resolution": "attested",
                "value": {
                    name: {"available": "AVX2 baseline", "current": "AVX2"}
                    for name in (
                        "add_float64_sum_proxy",
                        "exp_float64",
                        "log_float64",
                    )
                },
            },
            "OPENBLAS_CORETYPE": {"resolution": "attested", "value": "Haswell"},
            "OPENBLAS_L2_SIZE": {"resolution": "requested_no_runtime_query", "value": "2048"},
            "OPENBLAS_NUM_THREADS": {"resolution": "attested", "value": 1},
        },
        "mxcsr_negative_control": {
            "input_bits": "0000000000000001",
            "product_bits": "0000000000000002",
            "status": "subnormals_preserved",
        },
        "openblas": {
            **openblas,
            "core": "Haswell",
            "library": {
                "byte_count": 1,
                "path": "numpy.libs/libscipy_openblas.so",
                "sha256": "2" * 64,
            },
            "runtime_configuration": "OpenBLAS Haswell",
            "thread_count": 1,
        },
        "process_environment": environment,
    }
    return RuntimeAttestationArtifact(
        requested_environment_payload=rfc8785.dumps(cast(Any, environment)),
        requested_openblas_payload=rfc8785.dumps(cast(Any, openblas)),
        resolved_attestation_payload=rfc8785.dumps(cast(Any, resolved)),
    )


def attestation_payload() -> bytes:
    """Encode the internally consistent retained-runtime fixture."""

    return encode_runtime_attestation(runtime_artifact())


def write_source_closure(root: Path) -> None:
    """Write the semantic version data consumed by the synthetic generator."""

    path = root / SOURCE_VERSION_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(rfc8785.dumps(current_consumed_versions().document()))


def source_root(root: Path) -> Path:
    """Write one complete synthetic decision and generator-source tree."""

    decisions = root / "spec" / "decisions"
    decisions.mkdir(parents=True)
    write_source_closure(root)
    cpython_pin = ".".join(str(part) for part in sys.version_info[:2])
    for ordinal, decision_id in enumerate(PRE_GOLDEN_DECISION_IDS, start=1):
        document: dict[str, Any] = {"decision_id": decision_id, "revision": 1}
        if decision_id == "NUMERICS-001":
            document["normative_value"] = {"pinned_generation_profile": {"cpython": cpython_pin}}
        payload = rfc8785.dumps(document)
        (decisions / f"{decision_id}.json").write_bytes(payload + b"" * ordinal)
    return root
