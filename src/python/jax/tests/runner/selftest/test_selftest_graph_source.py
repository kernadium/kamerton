"""Authenticated selftest graph source and executor wiring; no device qualification."""

import hashlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Never, cast

import pytest
from kamerton_canonical.diagnostics.elementary_envelope import (
    canonical_elementary_envelope_catalog,
)
from kamerton_canonical.diagnostics.tolerance_asset_codec import decode_tolerance_asset
from kamerton_canonical.diagnostics.tolerance_resolution import ElementaryRouteBinding
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensor_records
from kamerton_python_shared.selftest.graph_comparison import (
    GraphSelftestJudging,
    judge_selftest_graph_capture,
)
from kamerton_python_shared.selftest.graph_stores import project_selftest_forward
from kamerton_python_shared.selftest.route_bindings import project_selftest_route_bindings

from kamerton_jax import engine
from kamerton_jax._internal import ordinary_runtime
from kamerton_jax.runner._ordinary_admission import ORDINARY_BUDGET, route_flushes_subnormals
from kamerton_jax.runner._ordinary_errors import OrdinaryRequestError
from kamerton_jax.runner._ordinary_graph import tensor_records
from kamerton_jax.runner.selftest import selftest_graph, selftest_native_graph
from kamerton_jax.runner.selftest.selftest_fixtures import (
    BuildSelftestFixtures,
    load_build_selftest_fixtures,
)
from kamerton_jax.runner.selftest.selftest_graph_inputs import prepare_graph_selftest
from runner.capabilities.test_current_capability_observation import _capability_request

_SOURCE_ROOT = Path(__file__).resolve().parents[6]


def _request(tmp_path: Path, dtype: str = "fp32", selection: str = "jax_grad") -> ParsedRequest:
    request = replace(_capability_request(tmp_path), verb="selftest", expected_outputs=())
    return replace(
        request,
        requested_execution=replace(
            request.requested_execution,
            compute_dtype=dtype,
            storage_dtype=dtype,
            configuration_id=selection,
        ),
    )


def _fixtures(tmp_path: Path) -> BuildSelftestFixtures:
    return load_build_selftest_fixtures(_SOURCE_ROOT, _request(tmp_path).requested_execution)


def _declaration(fixtures: BuildSelftestFixtures) -> dict[str, Any]:
    return next(
        row
        for row in fixtures.roster
        if row["fixture_id"].startswith("graph_case1a_forward_backward__")
    )


class WhenOriginalGraphInputsArePrepared:
    @pytest.mark.parametrize(
        "dtype",
        (pytest.param("fp32", id="fp32"), pytest.param("bf16", id="bf16")),
    )
    @pytest.mark.parametrize(
        "selection",
        (pytest.param("jax_grad", id="framework"),),
    )
    def should_bind_original_producer_bytes_for_each_declared_source_mode(
        self, tmp_path: Path, dtype: str, selection: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: authentic retained case1a and a selected mode, never case1b or regenerated state.
        fixtures = load_build_selftest_fixtures(
            _SOURCE_ROOT, _request(tmp_path, dtype, selection).requested_execution
        )

        def device_work_forbidden() -> Never:
            raise AssertionError("host input preparation allocated a device")

        monkeypatch.setattr(ordinary_runtime, "create_device_anchor", device_work_forbidden)
        # When: real configuration, parameters and logical sources authenticate before allocation.
        prepared = prepare_graph_selftest(fixtures)
        # Then: original payloads and selected native differentiation/stores survive unchanged.
        case = fixtures.case("1a", dtype)
        assert prepared.inputs.parameters == fixtures.case_artifact(case, "initial_parameters")
        assert (
            prepared.batch_identity
            == hashlib.sha256(fixtures.case_artifact(case, "logical_input")).hexdigest()
        )
        assert prepared.inputs.input_tensor.name == "input"
        assert prepared.inputs.target is not None and prepared.inputs.target.name == "target"
        execution = prepared.configuration.execution_configuration
        assert (execution.configuration_id, execution.compute_dtype, execution.storage_dtype) == (
            selection,
            dtype,
            dtype,
        )
        scope = fixtures.checking_scope(case, "phase01")
        assert scope.case_manifest_sha256 == fixtures.case_manifest_sha256(case)
        assert scope.manifest_payload == fixtures.artifact(scope.case_manifest_sha256)

    def should_refuse_a_crossed_declaration_before_any_native_capture(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a caller-replaced expected identity beside the authentic complete roster.
        fixtures = _fixtures(tmp_path)
        declaration = _declaration(fixtures)
        declaration["comparison"]["comparisons"][0]["expected_pack_identity"]["sha256"] = "0" * 64

        def capture_forbidden(*_arguments: object) -> Never:
            raise AssertionError("crossed denominator reached native execution")

        monkeypatch.setattr(selftest_graph, "capture_graph_selftest", capture_forbidden)
        # When: the real executor authenticates that caller-mutated declaration.
        with pytest.raises(ValueError, match="authenticated route row"):
            selftest_graph.execute_graph_selftest(
                fixtures, declaration, (), canonical_elementary_envelope_catalog()
            )
        # Then: the immutable build-owned denominator still has its original expected identity.
        assert (
            _declaration(fixtures)["comparison"]["comparisons"][0]["expected_pack_identity"][
                "sha256"
            ]
            != "0" * 64
        )


class WhenPreparedGraphExecutionJoinsTheExistingProduct:
    def should_propagate_native_failure_without_common_only_success(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an authentic ordinary request and retained inputs, but no executed device result.
        request = _request(tmp_path)
        observed = []

        def unavailable_capture(prepared: object) -> Never:
            observed.append(prepared)
            raise RuntimeError("test-owned native execution unavailable")

        monkeypatch.setattr(selftest_graph, "capture_graph_selftest", unavailable_capture)
        # When: the prepared executor reaches the genuine native capture entry.
        with pytest.raises(RuntimeError, match="native execution unavailable"):
            selftest_graph.execute_prepared_graph_selftest(
                request, _SOURCE_ROOT, (), canonical_elementary_envelope_catalog()
            )
        # Then: no golden digest, invented NoEvidence or four-row success replaces execution.
        assert len(observed) == 1

    def should_refuse_caller_fixture_selection_before_loading_inputs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a malformed request with request-controlled fixture bytes.
        request = replace(_request(tmp_path), configuration_json=b'{"fixture":"other"}')

        def fixture_work_forbidden(*_arguments: object) -> Never:
            raise AssertionError("invalid request reached fixture work")

        monkeypatch.setattr(selftest_graph, "load_build_selftest_fixtures", fixture_work_forbidden)
        # When: native request admission runs at the prepared entry.
        with pytest.raises(OrdinaryRequestError) as caught:
            selftest_graph.execute_prepared_graph_selftest(
                request, _SOURCE_ROOT, (), canonical_elementary_envelope_catalog()
            )
        # Then: this is the existing request refusal, not unsupported device success.
        assert caught.value.exit_code == 2

    @pytest.mark.parametrize(
        "selection",
        (pytest.param("jax_grad", id="framework"),),
    )
    def should_keep_selected_backward_and_all_gradient_stores_in_native_wiring(
        self, tmp_path: Path, selection: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: authenticated product inputs and explicit structural boundary doubles, not goldens.
        fixtures = load_build_selftest_fixtures(
            _SOURCE_ROOT, _request(tmp_path, selection=selection).requested_execution
        )
        prepared = prepare_graph_selftest(fixtures)
        registry = SimpleNamespace(parameter_generation_id="a" * 64)
        produced = SimpleNamespace(activation_cache=object())
        anchor, result = object(), object()
        seen: list[object] = []
        cache = tuple(
            TensorRecord(name=name, dtype=TensorDType.FP32, shape=(1,), payload=b"\x00\x00\x80\x3f")
            for name in (
                "activation_cache.blocks.00000000.next_residual_stream",
                "activation_cache.blocks.00000001.next_residual_stream",
                "activation_cache.output_projection",
            )
        )
        backwards = {
            role: encode_tensor_records(
                (
                    TensorRecord(
                        name=name, dtype=TensorDType.FP32, shape=(), payload=b"\x00\x00\x80\x3f"
                    ),
                ),
                ORDINARY_BUDGET,
            )
            for role, name in (
                ("backward_output", "loss"),
                ("gradient_snapshot", "parameter.weight"),
            )
        }

        def selected_backward(*arguments: object) -> object:
            seen.append(arguments)
            return result

        monkeypatch.setattr(ordinary_runtime, "create_device_anchor", lambda: anchor)
        monkeypatch.setattr(
            engine,
            "load_state",
            lambda *_arguments, **_keywords: SimpleNamespace(parameters=registry),
        )
        monkeypatch.setattr(engine, "forward", lambda *_arguments, **_keywords: produced)
        monkeypatch.setattr(selftest_native_graph, "bind_record", lambda _anchor, record: record)
        monkeypatch.setattr(
            selftest_native_graph, "capture_cache_records", lambda *_arguments: cache
        )
        monkeypatch.setattr(selftest_native_graph, "backward_with_jax_grad", selected_backward)
        monkeypatch.setattr(
            selftest_native_graph, "backward_payloads", lambda *_arguments: backwards
        )
        # When: the native executor captures both ordinary backward output and gradient snapshot.
        capture = selftest_native_graph.capture_graph_selftest(prepared)
        # Then: mode/transaction are unchanged and no required gradient payload is discarded.
        assert cast(tuple[object, ...], seen[0])[:3] == (
            prepared.configuration,
            registry,
            produced,
        )
        assert set(capture) == {"forward", "backward"}
        records = tensor_records(
            capture["backward"], hashlib.sha256(capture["backward"]).hexdigest()
        )
        assert {record.name for record in records} == {"loss", "parameter.weight"}
        assert all(record.payload == b"\x00\x00\x80\x3f" for record in records)


class WhenCheckingOnlyGraphRowsPreserveActualEvidence:
    @pytest.mark.parametrize(
        "fault", (pytest.param("unknown", id="unknown"), pytest.param("duplicate", id="duplicate"))
    )
    def should_reject_unknown_or_duplicate_whole_selftest_binding(
        self, tmp_path: Path, fault: str
    ) -> None:
        # Given: original retained assets and a forged or duplicate binding denominator.
        fixtures = _fixtures(tmp_path)
        case = fixtures.case("1a", "fp32")
        payload = fixtures.case_artifact(case, "phase01_forward_tolerance")
        asset = decode_tolerance_asset(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
        name = (
            "unknown" if fault == "unknown" else asset.route_envelope_requirements[0].requirement_id
        )
        binding = ElementaryRouteBinding(
            requirement_id=name, catalog_route_id="canonical_strict_math_v1"
        )
        bindings = (binding,) if fault == "unknown" else (binding, binding)
        # When: the actual complete-source projection authenticates all original requirements.
        with pytest.raises(CanonicalReferenceError, match="repeats or names an unknown"):
            project_selftest_route_bindings(fixtures, "fp32", bindings)
        # Then: invalid bindings cannot be silently discarded by the per-phase projection.
        assert bindings[0] is binding

    def should_retain_unresolved_case1a_verdicts_without_claiming_engine_agreement(
        self, tmp_path: Path
    ) -> None:
        # Given: authentic expected packs used twice solely as a canonical judge projection control.
        fixtures = _fixtures(tmp_path)
        case = fixtures.case("1a", "fp32")
        capture = {
            phase: fixtures.case_artifact(case, "phase01_expected_" + phase)
            for phase in ("forward", "backward")
        }
        requirements: dict[str, ElementaryRouteBinding] = {}
        for phase in ("forward", "backward"):
            payload = fixtures.case_artifact(case, "phase01_" + phase + "_tolerance")
            asset = decode_tolerance_asset(
                payload,
                expected_byte_count=len(payload),
                expected_sha256=hashlib.sha256(payload).hexdigest(),
            )
            requirements.update(
                (
                    row.requirement_id,
                    ElementaryRouteBinding(
                        requirement_id=row.requirement_id,
                        catalog_route_id="canonical_strict_math_v1",
                    ),
                )
                for row in asset.route_envelope_requirements
            )
        # When: the sole checking-only row renderer consumes the unchanged canonical verdicts.
        row = judge_selftest_graph_capture(
            fixtures,
            fixtures.execution,
            _declaration(fixtures),
            capture,
            GraphSelftestJudging(
                ORDINARY_BUDGET,
                tuple(requirements.values()),
                canonical_elementary_envelope_catalog(),
            ),
        )
        # Then: unavailable envelope evidence is explicit; this never grades actual JAX execution.
        comparisons = row["comparison_evidence"]["comparisons"]
        assert row["verdict"] == "no_evidence" and len(comparisons) == 17
        assert all(item["tolerance_result"]["status"] == "no_evidence" for item in comparisons)
        assert all(
            item["tolerance_result"]["reason_id"] == "unresolved_elementary_function_envelope"
            for item in comparisons
        )

    @pytest.mark.parametrize(
        "fault",
        (pytest.param("missing", id="missing-phase"), pytest.param("extra", id="extra-phase")),
    )
    def should_refuse_phase_omission_or_addition_before_judging(
        self, tmp_path: Path, fault: Literal["missing", "extra"]
    ) -> None:
        # Given: a complete retained declaration beside incomplete or invented captured phase roles.
        fixtures = _fixtures(tmp_path)
        capture = {"forward": b"not-a-pack"}
        if fault == "extra":
            capture.update(backward=b"not-a-pack", invented=b"not-a-pack")
        # When: the actual row renderer sees the wrong phase denominator before TensorPack reads.
        with pytest.raises(ValueError, match="exactly both actual phase"):
            judge_selftest_graph_capture(
                fixtures,
                fixtures.execution,
                _declaration(fixtures),
                capture,
                GraphSelftestJudging(ORDINARY_BUDGET, (), canonical_elementary_envelope_catalog()),
            )
        # Then: no candidate-selected phase or absent data becomes a numerical result.
        assert ("invented" in capture) == (fault == "extra")

    def should_reject_missing_cache_store_when_fixed_forward_roles_are_projected(self) -> None:
        # Given: an empty cache instead of the declared retained two-block forward stores.
        records: tuple[TensorRecord, ...] = ()
        # When: the pure store projection checks its fixed inventory.
        with pytest.raises(ValueError, match="complete required selftest store"):
            project_selftest_forward(records, "mean_squared_error")
        # Then: neither canonical nor expected intermediate records fill the missing output.
        assert records == ()

    def should_declare_subnormal_flushing_when_jax_route_is_cpu_versus_gpu(
        self, tmp_path: Path
    ) -> None:
        # Given: admitted JAX GPU and CPU routes.
        gpu_route = _request(tmp_path, "fp32").requested_execution
        cpu_route = replace(gpu_route, backend_id="cpu_jax", target_id="cpu", device_id="cpu")
        # When: each admitted JAX route reports its subnormal-flush declaration.
        observed = (route_flushes_subnormals(gpu_route), route_flushes_subnormals(cpu_route))
        # Then: JAX GPU stays IEEE non-flushing while JAX CPU declares subnormal flushing.
        assert observed == (False, True)
