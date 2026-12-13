"""HOST discovery repeatability checks; hard-refused backend/plugin/device execution."""

import importlib
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Never

import pytest

_CHILD_NODE = "_KAMERTON_JAX_HOST_GUARD_NODE"


def _fresh_control_completed(request: pytest.FixtureRequest) -> bool:
    """Run this exact control in a fresh interpreter, not a cleared live backend."""
    if os.environ.get(_CHILD_NODE) == request.node.nodeid:
        return False
    assert _CHILD_NODE not in os.environ, "foreign HOST guard node"
    configuration = request.config.inipath
    assert configuration is not None
    node = str(request.node.path) + "::" + request.node.nodeid.split("::", 1)[1]
    environment = {**os.environ, _CHILD_NODE: request.node.nodeid}
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "--strict-config",
            "--strict-markers",
            "-W",
            "error",
            "-q",
            "-c",
            str(configuration),
            node,
        ],
        env=environment,
        capture_output=True,
        text=True,
        # A fresh interpreter collects and imports the pinned JAX SDK while the suite's other
        # workers compile; five minutes still ends a hung control.
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return True


@pytest.fixture(autouse=True)
def refuse_device_execution(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[None]:
    """Use the pinned SDK for types only; initialize no backend or plugin."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(name, "")
    if _CHILD_NODE not in os.environ:
        yield
        return
    assert os.environ[_CHILD_NODE] == request.node.nodeid, "foreign HOST guard node"
    sdk = importlib.import_module("jax")
    bridge = importlib.import_module("jax._src.xla_bridge")
    before = tuple(bridge._backends)
    assert not before, "SDK import initialized a backend before HOST admission"

    def forbidden(*_arguments: object, **_keywords: object) -> Never:
        raise AssertionError("HOST discovery attempted backend/plugin/device execution")

    for name in ("devices", "local_devices", "device_put", "device_get"):
        monkeypatch.setattr(sdk, name, forbidden)
    for name in ("get_backend", "backends", "_init_backend", "register_plugin"):
        monkeypatch.setattr(bridge, name, forbidden)
    # Existing data_type_backend creates lazy jit wrappers at import, not executables.
    # Permit that registration only under the guards above; never call/lower them.
    for name in (
        "kamerton_jax.runner.capabilities.prepared_capability_roster",
        "kamerton_jax.runner.capabilities.public_capabilities",
        "kamerton_jax.runner._ordinary_report",
        "runner.capabilities.test_public_capabilities",
    ):
        importlib.import_module(name)
    monkeypatch.setattr(sdk, "jit", forbidden)
    yield
    assert tuple(bridge._backends) == before, "HOST metadata initialized a backend"


class WhenRepeatabilityDiscoveryHasNoMode:
    def should_reject_unknown_selector_before_loading_backend(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
    ) -> None:
        if _fresh_control_completed(request):
            return
        # Given: the existing public parser control is loaded only after backend refusal guards.
        support = importlib.import_module("runner.capabilities.test_public_capabilities")
        # When: the control submits an unregistered selector to public dispatch.
        support.WhenOwnObservationsBecomePublicAnswers().should_refuse_an_unknown_selector_before_capability_capture(
            tmp_path, monkeypatch
        )
        # Then: the control's exact parse/refusal assertions ran without backend initialization.
        assert not importlib.import_module("jax._src.xla_bridge")._backends

    @pytest.mark.parametrize(
        "verb", ["init", "forward", "selftest"], ids=["init", "forward", "selftest"]
    )
    def should_dispatch_bf16_control_under_the_early_backend_guard(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        verb: str,
        request: pytest.FixtureRequest,
    ) -> None:
        if _fresh_control_completed(request):
            return
        # Given: source dispatch uses an explicitly synthetic executor, never actual JAX work.
        support = importlib.import_module("runner.test_preview_numeric_offering")
        # When: the exact existing BF16 dispatch control runs inside the backend refusal fixture.
        support.WhenBf16IsRequestedFromPreview().should_dispatch_without_a_mode_guard_when_bf16_is_requested(
            tmp_path, monkeypatch, verb
        )
        # Then: route dispatch assertions cannot conceal a backend or device call.
        assert not importlib.import_module("jax._src.xla_bridge")._backends

    def should_keep_sdk_registration_backend_free(self, request: pytest.FixtureRequest) -> None:
        if _fresh_control_completed(request):
            return
        # Given: the guarded fixture imports the exact native metadata owners.
        # When: the declared operation is exercised below.
        sdk = importlib.import_module("jax")
        bridge = importlib.import_module("jax._src.xla_bridge")
        # Then: SDK/lazy-wrapper registration has created no backend or plugin.
        assert not bridge._backends
        with pytest.raises(AssertionError, match="HOST discovery attempted"):
            sdk.devices()
        plugins = sorted(name for name in sys.modules if name.startswith("jax_plugins."))
        assert not plugins
        print(
            "HOST SDK identity:",
            sdk.__version__,
            sdk.__file__,
            "backends:",
            (),
            "plugins:",
            plugins,
        )

    def should_keep_all_four_unique_complete_routes_without_a_selector(
        self, request: pytest.FixtureRequest
    ) -> None:
        if _fresh_control_completed(request):
            return
        # Given: the actual engine-owned build roster, not regenerated fixtures.
        owner = importlib.import_module(
            "kamerton_jax.runner.capabilities.prepared_capability_roster"
        )
        # When: the source residency denominator is projected without execution.
        rows = owner.prepared_training_residency_rows()
        # Then: two routes times the single jax_grad configuration times two precisions.
        assert len(rows) == len(owner.PREPARED_EXECUTION_ROUTES) == 4
        assert all(len(row["resolved_execution"]) == 11 for row in rows)

    def should_publish_the_same_routes_without_rewriting_unknown_predicates(
        self, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
    ) -> None:
        if _fresh_control_completed(request):
            return
        # Given: the existing fully synthetic HOST observation fixture, never a GPU result.
        support = importlib.import_module("runner.capabilities.test_public_capabilities")
        owner = importlib.import_module("kamerton_jax.runner.capabilities.public_capabilities")
        roster = importlib.import_module(
            "kamerton_jax.runner.capabilities.prepared_capability_roster"
        )
        admission = importlib.import_module("kamerton_jax.runner._ordinary_admission")
        evidence = importlib.import_module("kamerton_python_shared.capability.payloads")
        synthetic = support._synthetic_capture()
        document = json.loads(synthetic.document_bytes)
        document["prepared_training_state_residency"] = list(
            roster.prepared_training_residency_rows()
        )
        monkeypatch.setattr(
            owner,
            "capture_public_observations",
            lambda _anchor, _route: evidence.CapturedCapabilityEvidence(
                json.dumps(document).encode(), synthetic.payloads
            ),
        )
        # When: the actual capability projection publishes its source declaration.
        captured = owner.capture_public_capabilities(
            None, admission.JAX_GPU_ROUTE, "evidence.json", ("host",)
        )
        result = captured.capabilities
        # Then: no assessment turns absent matrix/library evidence into False.
        assert result["repeatability"] == [
            {
                "resolved_execution": row["resolved_execution"],
                "declaration": "repeatable",
                "status": "not_assessed",
            }
            for row in result["training_state_residency"]
        ]
        assert len(result["repeatability"]) == 4
        prefix = "python_jax.gpu_jax.project_owned_jax"
        expected_predicates: dict[str, object] = {f"{prefix}.target_identity_observed": True}
        for dtype in ("bf16", "fp32"):
            expected_predicates[f"{prefix}.{dtype}.type_present"] = True
            expected_predicates[f"{prefix}.{dtype}.library_accelerated"] = False
            expected_predicates[f"{prefix}.{dtype}.native_matrix_core_on_this_device"] = (
                "not_claimed"
            )
        assert {
            row["predicate_id"]: row["predicate_value"] for row in result["predicate_rows"]
        } == expected_predicates

    def should_keep_nonfinite_exit_three_without_a_mode_gate(
        self, request: pytest.FixtureRequest
    ) -> None:
        if _fresh_control_completed(request):
            return
        # Given: a typed nonfinite failure before any state/output publication.
        reports = importlib.import_module("kamerton_jax.runner._ordinary_report")
        kernels = importlib.import_module("kamerton_jax.kernels.errors")
        # When: the actual ordinary classifier maps the unchanged numerical error.
        failure = reports.classify_failure(
            kernels.KernelError(kernels.KernelErrorCode.NONFINITE, "synthetic NaN")
        )
        # Then: metadata assessment cannot downgrade a mandatory exit3.
        assert failure.status == "non_finite" and failure.exit_code == 3
