"""Retained optimizer input/authentication and complete private executor controls, CPU only."""

from dataclasses import dataclass, field, replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Never

import pytest
from kamerton_canonical.diagnostics.elementary_envelope import (
    canonical_elementary_envelope_catalog,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    decode_optimizer_state_artifact,
)
from kamerton_python_shared.selftest.optimizer_sources import retained_optimizer_payloads

from kamerton_jax import engine, optimizer
from kamerton_jax._internal import ordinary_runtime
from kamerton_jax.runner._ordinary_errors import OrdinaryRequestError
from kamerton_jax.runner.selftest import (
    selftest_execution,
    selftest_native_optimizer,
    selftest_optimizer,
)
from kamerton_jax.runner.selftest.selftest_fixtures import (
    BuildSelftestFixtures,
    load_build_selftest_fixtures,
)
from kamerton_jax.runner.selftest.selftest_optimizer_capture import authenticated_optimizer_capture
from kamerton_jax.runner.selftest.selftest_optimizer_inputs import (
    PreparedOptimizerSelftest,
    prepare_optimizer_selftest,
)
from runner.selftest.test_selftest_graph_source import _SOURCE_ROOT, _request


@dataclass
class _OptimizerOperationDouble:
    """Observe the actual native orchestration joins without executing device numerics."""

    prepared: PreparedOptimizerSelftest
    parameters: object = field(default_factory=object)
    gradients: object = field(default_factory=object)
    next_parameters: object = field(default_factory=object)
    state: object = field(default_factory=object)
    next_state: object = field(default_factory=object)
    anchor: object = field(default_factory=object)
    ledger: object = field(default_factory=object)
    dumped: object = field(default_factory=object)
    seen: list[object] = field(default_factory=list)

    def load_state(
        self,
        configuration: object,
        source: BytesIO,
        identity: object,
        device_anchor: object,
        **_options: object,
    ) -> SimpleNamespace:
        assert (configuration, source.read(), identity, device_anchor) == (
            self.prepared.configuration,
            self.prepared.parameters,
            self.prepared.parameter_identity,
            self.anchor,
        )
        self.seen.append("parameters")
        return SimpleNamespace(parameters=self.parameters)

    def load_optimizer(
        self, configuration: object, registry: object, payloads: object, identity: object
    ) -> SimpleNamespace:
        assert (configuration, registry, payloads, identity) == (
            self.prepared.configuration,
            self.parameters,
            self.prepared.state,
            self.prepared.descriptor_identity,
        )
        self.seen.append("state")
        return SimpleNamespace(
            optimizer_state=self.state, neuron_reset_generation_ledger=self.ledger
        )

    def restore_gradients(
        self, configuration: object, registry: object, records: object, **options: object
    ) -> object:
        assert (configuration, registry, records) == (
            self.prepared.configuration,
            self.parameters,
            self.prepared.gradients,
        )
        assert options == {"batch_identity": self.prepared.batch_identity, "borrowed_views": ()}
        self.seen.append("gradients")
        return self.gradients

    def apply(
        self,
        configuration: object,
        registry: object,
        incoming: object,
        current: object,
        **options: object,
    ) -> tuple[object, object]:
        assert (configuration, registry, incoming, current) == (
            self.prepared.configuration,
            self.parameters,
            self.gradients,
            self.state,
        )
        assert options == {"freeze_selection": self.prepared.freeze_selection}
        self.seen.append("apply")
        return self.next_parameters, self.next_state

    def dump(self, configuration: object, registry: object, candidate: SimpleNamespace) -> object:
        assert (configuration, registry) == (self.prepared.configuration, self.next_parameters)
        assert (candidate.optimizer_state, candidate.neuron_reset_generation_ledger) == (
            self.next_state,
            self.ledger,
        )
        self.seen.append("dump")
        return self.dumped


def _fixtures(tmp_path: Path, dtype: str = "fp32") -> BuildSelftestFixtures:
    return load_build_selftest_fixtures(_SOURCE_ROOT, _request(tmp_path, dtype).requested_execution)


def _declaration(fixtures: BuildSelftestFixtures) -> dict[str, Any]:
    return next(
        row for row in fixtures.roster if row["fixture_id"].startswith("optimizer_apply_kat__")
    )


class WhenOriginalOptimizerInputsArePrepared:
    @pytest.mark.parametrize(
        "dtype", (pytest.param("fp32", id="fp32"), pytest.param("bf16", id="bf16"))
    )
    @pytest.mark.parametrize(
        "roster_id", (pytest.param("2a", id="adamw32"), pytest.param("3", id="hybrid-q8"))
    )
    @pytest.mark.parametrize(
        "ordinal",
        (
            pytest.param(1, id="apply-1"),
            pytest.param(2, id="apply-2"),
            pytest.param(3, id="apply-3"),
            pytest.param(4, id="apply-4"),
        ),
    )
    def should_authenticate_all_retained_applies_without_native_device_work(
        self, tmp_path: Path, dtype: str, roster_id: str, ordinal: int
    ) -> None:
        # Given: original starting parameters/state/ledger/gradients and freeze selections.
        fixtures = _fixtures(tmp_path, dtype)
        # When: native host input/checking adapters authenticate the actual retained bytes.
        prepared = prepare_optimizer_selftest(fixtures, roster_id, ordinal)
        capture = authenticated_optimizer_capture(
            prepared.configuration,
            prepared.parameters,
            prepared.parameter_identity,
            prepared.state,
            prepared.descriptor_identity,
        )
        # Then: preserved producer epochs, full gradients and FP32 checking stores remain intact.
        assert (
            capture.parameter_generation_id == prepared.parameter_identity.parameter_generation_id
        )
        assert capture.parameter_fingerprint == prepared.parameter_identity.parameter_fingerprint
        assert set(capture.result.parameter_registry) == {
            record.name for record in prepared.gradients
        }
        assert all(
            not value.flags.writeable for value in capture.result.parameter_registry.values()
        )
        assert prepared.configuration.execution_configuration.compute_dtype == dtype

    @pytest.mark.parametrize(
        ("fault", "expected_message"),
        (
            pytest.param(
                "epoch",
                "optimizer capture does not bind the actual parameter epoch/state/ledger",
                id="epoch",
            ),
            pytest.param(
                "fingerprint",
                "selftest parameter capture differs from actual byte identity",
                id="fingerprint",
            ),
            pytest.param(
                "descriptor",
                "optimizer state artifact SHA-256 mismatch",
                id="descriptor",
            ),
        ),
    )
    def should_reject_forged_capture_identity_before_canonical_judging(
        self, tmp_path: Path, fault: str, expected_message: str
    ) -> None:
        # Given: one actual retained input with an altered epoch, fingerprint or descriptor digest.
        prepared = prepare_optimizer_selftest(_fixtures(tmp_path), "2a", 1)
        artifact, descriptor = prepared.parameter_identity, prepared.descriptor_identity
        if fault == "epoch":
            artifact = replace(artifact, parameter_generation_id="0" * 64)
        elif fault == "fingerprint":
            artifact = replace(artifact, parameter_fingerprint="0" * 64)
        else:
            descriptor = replace(descriptor, sha256="0" * 64)
        # When: the actual native checking adapter receives crossed authority.
        with pytest.raises(ValueError, match=expected_message):
            authenticated_optimizer_capture(
                prepared.configuration, prepared.parameters, artifact, prepared.state, descriptor
            )
        # Then: original retained input/output bytes are not regenerated or rebound.
        assert prepared.parameter_identity != artifact or prepared.descriptor_identity != descriptor

    def should_authenticate_expected_next_state_only_as_checking_dto(self, tmp_path: Path) -> None:
        # Given: independently retained next-state members, never an engine-produced result.
        fixtures = _fixtures(tmp_path)
        prepared = prepare_optimizer_selftest(fixtures, "3", 1)
        case = fixtures.case("3", "fp32")
        parameters = fixtures.case_artifact(case, "apply01_next_parameters")
        state, identity = retained_optimizer_payloads(fixtures, case, "apply01_next")
        descriptor = decode_optimizer_state_artifact(
            state.descriptor_bytes,
            expected_byte_count=identity.byte_count,
            expected_sha256=identity.sha256,
        )
        # When: the same read-only adapter authenticates original expected storage for its judge.
        golden = selftest_optimizer._authenticate_expected(
            prepared.configuration, parameters, state, identity
        )
        # Then: no optimizer executes, and expected parameter generation is preserved.
        assert golden.parameter_generation_id == descriptor.parameter_generation_id


class WhenTheCompletePreparedSelftestExecutes:
    def should_retain_all_six_nonpassing_wire_rows_in_original_roster_order(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: authenticated declarations and deliberately nonpassing wire-only operation doubles.
        fixtures = _fixtures(tmp_path)
        roster = fixtures.roster
        rows = {
            row["fixture_id"]: {
                "fixture_id": row["fixture_id"],
                "comparison_kind": row["comparison"]["kind"],
                "expected_identity": [],
                "observed_identity": [],
                "comparison_evidence": {},
                "verdict": "failed"
                if row["comparison"]["kind"] == "exact_bytes"
                else "no_evidence",
            }
            for row in roster
        }
        common = tuple(
            rows[row["fixture_id"]] for row in roster if row["comparison"]["kind"] == "exact_bytes"
        )
        seen: list[str] = []

        def numerical(
            _fixtures: BuildSelftestFixtures, declaration: dict[str, Any], *_judging: object
        ) -> dict[str, Any]:
            seen.append(declaration["fixture_id"])
            return rows[declaration["fixture_id"]]

        monkeypatch.setattr(
            selftest_execution, "execute_common_selftests", lambda _fixtures: common
        )
        monkeypatch.setattr(selftest_execution, "execute_graph_selftest", numerical)
        monkeypatch.setattr(selftest_execution, "execute_prepared_optimizer_selftest", numerical)
        # When: the real complete executor joins the four common and both numerical rows.
        result = selftest_execution.execute_prepared_selftest(
            _request(tmp_path), _SOURCE_ROOT, (), canonical_elementary_envelope_catalog()
        )
        # Then: all original rows remain nonpassing; mocks establish no physical/numerical result.
        assert [row["fixture_id"] for row in result] == [row["fixture_id"] for row in roster]
        assert seen == [
            row["fixture_id"] for row in roster if row["comparison"]["kind"] == "numerical"
        ]
        assert all(row["verdict"] in ("failed", "no_evidence") for row in result)

    def should_join_native_load_apply_and_complete_dump_without_expected_output_inputs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: real retained starting inputs; structural doubles only at native SDK operations.
        prepared = prepare_optimizer_selftest(_fixtures(tmp_path), "3", 3)
        operations = _OptimizerOperationDouble(prepared)
        monkeypatch.setattr(ordinary_runtime, "create_device_anchor", lambda: operations.anchor)
        monkeypatch.setattr(engine, "load_state", operations.load_state)
        monkeypatch.setattr(
            selftest_native_optimizer, "compose_optimizer_state_load", operations.load_optimizer
        )
        monkeypatch.setattr(
            selftest_native_optimizer, "restore_gradient_records", operations.restore_gradients
        )
        monkeypatch.setattr(selftest_native_optimizer, "state_tensor_views", lambda _state: ())
        monkeypatch.setattr(selftest_native_optimizer, "compose_optimizer_step", operations.apply)
        monkeypatch.setattr(optimizer, "OptimizerStateAndLedger", SimpleNamespace)
        monkeypatch.setattr(
            selftest_native_optimizer, "compose_optimizer_state_dump", operations.dump
        )
        monkeypatch.setattr(
            selftest_native_optimizer,
            "capture_parameter_state",
            lambda *_args: (b"actual-own-capture", prepared.parameter_identity),
        )
        # When: the real private orchestration joins native operation boundaries.
        capture = selftest_native_optimizer.capture_optimizer_selftest(prepared)
        # Then: producer inputs/freeze/ledger are retained, and both actual dumps are returned.
        assert operations.seen == ["parameters", "state", "gradients", "apply", "dump"]
        assert capture.parameters == b"actual-own-capture" and capture.state is operations.dumped

    def should_refuse_crossed_optimizer_declaration_before_native_capture(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a caller-modified declaration and a native operation that must remain unreachable.
        fixtures = _fixtures(tmp_path)
        row = _declaration(fixtures)
        row["comparison"]["variants"].pop()

        def forbidden(*_arguments: object) -> Never:
            raise AssertionError("crossed declaration reached native capture")

        monkeypatch.setattr(selftest_optimizer, "capture_optimizer_selftest", forbidden)
        # When: the real optimizer executor validates its complete original denominator.
        with pytest.raises(ValueError, match="authenticated route row"):
            selftest_optimizer.execute_prepared_optimizer_selftest(
                fixtures, row, (), canonical_elementary_envelope_catalog()
            )
        # Then: the original build inventory still contains both declared optimizer variants.
        assert len(_declaration(fixtures)["comparison"]["variants"]) == 2

    def should_propagate_missing_device_instead_of_common_only_success(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: actual four common rows and unavailable native graph execution.
        def unavailable(*_arguments: object) -> Never:
            raise RuntimeError("physical JAX device not executed")

        monkeypatch.setattr(selftest_execution, "execute_graph_selftest", unavailable)
        # When: complete selftest composition reaches its required graph row.
        with pytest.raises(RuntimeError, match="physical JAX device not executed"):
            selftest_execution.execute_prepared_selftest(
                _request(tmp_path), _SOURCE_ROOT, (), canonical_elementary_envelope_catalog()
            )
        # Then: no four-row partial success is returned as the full six-row selftest.
        assert len(_fixtures(tmp_path).roster) == 6

    def should_reject_bad_request_before_any_fixture_or_executor(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: caller fixture selection in a supposedly empty selftest request.
        request = replace(_request(tmp_path), configuration_json=b'{"fixture":"other"}')

        def forbidden(*_arguments: object) -> Never:
            raise AssertionError("invalid request reached retained resources")

        monkeypatch.setattr(selftest_execution, "load_build_selftest_fixtures", forbidden)
        # When: the full prepared entry uses the existing closed request admission.
        with pytest.raises(OrdinaryRequestError):
            selftest_execution.execute_prepared_selftest(
                request, _SOURCE_ROOT, (), canonical_elementary_envelope_catalog()
            )
        # Then: public request admission was not bypassed by internal source completion.
        assert request.configuration_json != b"{}"
