"""Focused ordering, closure, census, root-locator, and scratch-replay checks."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from pytest import MonkeyPatch

import kamerton_canonical.runner.suite.suite_generation as suite_generation_module
from kamerton_canonical.configuration import ConfigurationRecord, configuration_sha256
from kamerton_canonical.data_type import FloatTensor, NumericMode, Target
from kamerton_canonical.diagnostics.tolerance_contract import ELEMENTARY_ENVELOPE_CATALOG_KIND
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.artifact_identity import (
    MANDATORY_ROSTER,
    ArtifactReference,
    GenerationIdentity,
)
from kamerton_canonical.runner.scenarios.scenario_generation import scenario_definition
from kamerton_canonical.runner.suite.suite_artifact_writer import SuiteObjectWriter
from kamerton_canonical.runner.suite.suite_authority import GENERATOR_ID, GenerationProducer
from kamerton_canonical.runner.suite.suite_case_generation import (
    CaseExecutionMaterial,
    FinalizedCaseManifest,
    PendingCaseManifest,
)
from kamerton_canonical.runner.suite.suite_case_material import (
    CaseInputMaterial,
    GraphEvidenceMaterial,
)
from kamerton_canonical.runner.suite.suite_generation import (
    GeneratedSuite,
    _assert_cross_variant_first_apply,
    _assert_logical_pairing,
    _collect_mandatory_cases,
    _execute_case,
    _suite_case_references,
    _SuiteExecutionContext,
    generate_authenticated_suite,
    verify_byte_clean_replay,
)
from kamerton_canonical.runner.suite.suite_records import decode_suite_manifest
from tests.suite.test_suite_case_generation import _identity

_GOLDEN_BEARING_CASE_COUNT = len(MANDATORY_ROSTER) * 2


def _install_fast_case_assembly(monkeypatch: MonkeyPatch) -> list[tuple[str, NumericMode]]:
    observed: list[tuple[str, NumericMode]] = []

    def execute(
        roster_id: str,
        mode: NumericMode,
        context: _SuiteExecutionContext,
        shared_parameters: object,
    ) -> CaseExecutionMaterial:
        del shared_parameters
        assert context.elementary_envelope_catalog_payload
        observed.append((roster_id, mode))
        configuration_payload = f"configuration:{roster_id}:{mode}".encode()
        return CaseExecutionMaterial(
            material=CaseInputMaterial(
                definition=scenario_definition(roster_id),
                numeric_mode=mode,
                configuration_record=cast(ConfigurationRecord, object()),
                configuration_payload=configuration_payload,
                configuration_byte_count=len(configuration_payload),
                configuration_digest=configuration_sha256(configuration_payload),
                optimizer_configuration=None,
                input_tensor=cast(FloatTensor, object()),
                target=cast(Target, object()),
                parameter_registry={},
                logical_input_payload=b"logical-input",
                logical_target_payload=b"logical-target",
                effective_input_payload=b"effective-input",
                effective_target_payload=b"effective-target",
                initial_parameters_payload=b"initial-parameters",
                adversarial_fixture=None,
            ),
            graph=None,
            training=None,
            tolerances=(),
        )

    def assemble(
        writer: SuiteObjectWriter,
        execution: CaseExecutionMaterial,
        runtime_attestation: ArtifactReference,
    ) -> PendingCaseManifest:
        del runtime_attestation
        material = execution.material
        reference = writer.add(
            f"case-input:{material.definition.roster_id}:{material.numeric_mode}".encode(),
            role="case_input",
            contract_id="kamerton:tensorpack:1.0",
            media_type="application/vnd.kamerton.tensorpack.v1",
        )
        return PendingCaseManifest(
            material=material,
            artifacts=(reference,),
            comparison_sites=("loss",),
        )

    def build(**arguments: object) -> GenerationIdentity:
        assert arguments["producer"] == GenerationProducer(
            generator_id=GENERATOR_ID,
            executing_source_root=Path(suite_generation_module.__file__).resolve().parents[5],
        )
        return _identity()

    monkeypatch.setattr(suite_generation_module, "build_generation_identity", build)
    monkeypatch.setattr(suite_generation_module, "_execute_case", execute)
    monkeypatch.setattr(suite_generation_module, "assemble_case_artifacts", assemble)
    monkeypatch.setattr(
        suite_generation_module, "_assert_cross_variant_first_apply", lambda _: None
    )
    return observed


class WhenTheCompleteSuiteIsAssembled:
    def should_bind_actual_runtime_inputs_when_the_same_payload_is_retained(self) -> None:
        # Given: one generation identity and distinct immediate runtime input declarations.
        identity = _identity()

        # When: each artifact declares its actual immediate inputs at the current writer API.
        original, updated = (
            SuiteObjectWriter(identity).add(
                b"unchanged-stores",
                role="retained",
                contract_id="kamerton:retained:1.0",
                media_type="application/json",
                input_sha256=inputs,
            )
            for inputs in ((), ("d" * 64,))
        )

        # Then: payload identity is unchanged while the actual additional input is bound.
        assert original.path == updated.path and original.sha256 == updated.sha256
        assert original.provenance.input_sha256 == ()
        assert updated.provenance.input_sha256 == ("d" * 64,)

    def should_emit_all_nonmanifests_then_cases_then_the_suite(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: fast deterministic execution for the complete governed roster
        observed = _install_fast_case_assembly(monkeypatch)

        # When: the authenticated suite is assembled
        generated = generate_authenticated_suite(
            source_root=Path(),
            reference_revision="1" * 40,
            runtime_attestation_payload=b"authenticated-runtime-wrapper",
        )

        # Then: the census, catalog, closure, and emission order are exact
        assert observed == [
            *((roster, mode) for roster in MANDATORY_ROSTER for mode in ("bf16", "fp32")),
            ("4", "bf16"),
        ]
        snapshot = generated.snapshot()
        root_payload = snapshot[generated.suite_reference.path]
        decoded = decode_suite_manifest(
            root_payload,
            expected_byte_count=int(generated.suite_reference.byte_count),
            expected_sha256=generated.suite_reference.sha256,
        )
        assert len(decoded.cases) == _GOLDEN_BEARING_CASE_COUNT
        assert tuple(item.roster_id for item in decoded.diagnostics) == ("4",)
        catalogs = tuple(
            reference
            for reference in decoded.outputs
            if reference.role == ELEMENTARY_ENVELOPE_CATALOG_KIND
        )
        assert len(catalogs) == 1
        assert snapshot[catalogs[0].path]
        assert generated.emission_order[-1] == generated.suite_reference.path
        case_paths = {item.manifest.path for item in decoded.cases}
        case_paths.update(item.manifest.path for item in decoded.diagnostics)
        first_case_index = min(generated.emission_order.index(path) for path in case_paths)
        assert all(
            path in generated.emission_order[:first_case_index]
            for path in {
                reference.path for reference in decoded.outputs if reference.path not in case_paths
            }
        )
        assert frozenset(reference.path for reference in decoded.outputs) == frozenset(
            generated.emission_order[:-1]
        )

    def should_match_a_second_independent_scratch_image(self, monkeypatch: MonkeyPatch) -> None:
        # Given: two independent generations from identical authenticated inputs
        _install_fast_case_assembly(monkeypatch)
        first = generate_authenticated_suite(
            source_root=Path(),
            reference_revision="1" * 40,
            runtime_attestation_payload=b"authenticated-runtime-wrapper",
        )
        second = generate_authenticated_suite(
            source_root=Path(),
            reference_revision="1" * 40,
            runtime_attestation_payload=b"authenticated-runtime-wrapper",
        )

        # When: their complete scratch images are compared
        verify_byte_clean_replay(first, second)
        second.bundle.add_object(b"unexpected-extra-object")

        # Then: equality passes and any extra object is refused
        with pytest.raises(CanonicalReferenceError, match="not byte-clean"):
            verify_byte_clean_replay(first, second)


class WhenCrossVariantApplyOneIsChecked:
    def should_require_exact_parameter_bytes_in_both_modes(self) -> None:
        # Given: matching first-apply parameters for both training variants and modes
        matching = {
            (roster, mode): f"{mode}-same".encode()
            for roster in ("2b", "3")
            for mode in cast(tuple[NumericMode, ...], ("bf16", "fp32"))
        }

        # When: matching and then changed cross-variant bytes are checked
        _assert_cross_variant_first_apply(matching)
        matching[("3", "bf16")] = b"different"

        # Then: only the changed bytes are refused
        with pytest.raises(CanonicalReferenceError, match="first-apply parameters diverged"):
            _assert_cross_variant_first_apply(matching)


class WhenSuiteAssemblyEdgesAreInvalid:
    @pytest.mark.parametrize("has_optimizer", (False, True), ids=("graph", "training"))
    def test_should_select_exactly_one_execution_path_when_case_material_is_dispatched(
        self, has_optimizer: bool, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: case material with either structural optimizer absence or presence
        material = cast(
            CaseInputMaterial,
            SimpleNamespace(optimizer_configuration=object() if has_optimizer else None),
        )
        graph = cast(GraphEvidenceMaterial, object())
        training = object()
        context = _SuiteExecutionContext(
            generation_identity=_identity(),
            elementary_envelope_catalog_payload=b"catalog",
        )
        monkeypatch.setattr(
            suite_generation_module, "materialize_case_inputs", lambda *_, **__: material
        )
        monkeypatch.setattr(suite_generation_module, "execute_case_graph", lambda _: graph)
        monkeypatch.setattr(suite_generation_module, "execute_training_case", lambda *_: training)
        monkeypatch.setattr(
            suite_generation_module, "generate_case_tolerances", lambda *_, **__: ()
        )

        # When: the internal case dispatcher executes
        result = _execute_case("1a", "bf16", context, None)

        # Then: graph and training evidence remain structurally exclusive
        assert (result.graph, result.training) == (
            (None, training) if has_optimizer else (graph, None)
        )

    def test_should_refuse_missing_pairing_decision_and_duplicate_case_keys(self) -> None:
        # Given: complete logical pairs plus one absent decision and duplicate case key
        logical = {
            (roster, mode): (b"input", b"target", b"parameters")
            for roster in MANDATORY_ROSTER
            for mode in cast(tuple[NumericMode, ...], ("bf16", "fp32"))
        }
        duplicate = cast(
            FinalizedCaseManifest,
            SimpleNamespace(
                manifest=SimpleNamespace(roster_id="1a", numeric_mode="bf16"),
                reference=object(),
            ),
        )

        # When: each finite identity or pairing invariant is checked
        # Then: omitted, mode-divergent, reused-divergent, and duplicate values are refused
        paired = dict(logical)
        paired[("1a", "fp32")] = (b"changed", b"target", b"parameters")
        with pytest.raises(CanonicalReferenceError, match="paired modes"):
            _assert_logical_pairing(paired)
        reused = dict(logical)
        reused[("3", "bf16")] = reused[("3", "fp32")] = (b"other", b"target", b"parameters")
        with pytest.raises(CanonicalReferenceError, match="reuse case 2b"):
            _assert_logical_pairing(reused)
        with pytest.raises(CanonicalReferenceError, match="not unique"):
            _suite_case_references((duplicate, duplicate))

    def test_should_capture_first_apply_bytes_when_training_pairs_are_collected(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: cheap executions whose paired training rows expose first-apply bytes
        def execute(
            roster_id: str,
            mode: NumericMode,
            _context: _SuiteExecutionContext,
            _shared_parameters: object,
        ) -> CaseExecutionMaterial:
            training = (
                SimpleNamespace(applies=(SimpleNamespace(next_parameters_payload=mode.encode()),))
                if roster_id in ("2b", "3")
                else None
            )
            material = SimpleNamespace(
                parameter_registry={},
                logical_input_payload=b"input",
                logical_target_payload=b"target",
                initial_parameters_payload=b"parameters",
            )
            return cast(
                CaseExecutionMaterial, SimpleNamespace(material=material, training=training)
            )

        monkeypatch.setattr(suite_generation_module, "_execute_case", execute)
        monkeypatch.setattr(
            suite_generation_module,
            "assemble_case_artifacts",
            lambda *_: cast(PendingCaseManifest, object()),
        )
        writer = SuiteObjectWriter(_identity())
        runtime = writer.add(
            b"runtime",
            role="runtime",
            contract_id="kamerton:runtime_attestation:1.0",
            media_type="application/json",
        )
        context = _SuiteExecutionContext(
            generation_identity=_identity(),
            elementary_envelope_catalog_payload=b"catalog",
        )

        # When: all mandatory rows are collected
        state = _collect_mandatory_cases(writer, runtime, context)

        # Then: both variants and modes retain their first-apply parameter bytes
        assert state.first_apply == {
            (roster, mode): mode.encode()
            for roster in ("2b", "3")
            for mode in cast(tuple[NumericMode, ...], ("bf16", "fp32"))
        }

    def test_should_refuse_manifest_collision_before_suite_construction(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: fast case assembly whose finalized manifest aliases an earlier object
        _install_fast_case_assembly(monkeypatch)

        def collide(
            writer: SuiteObjectWriter,
            _pending: tuple[PendingCaseManifest, ...],
            _identity_value: GenerationIdentity,
        ) -> tuple[FinalizedCaseManifest, ...]:
            return (
                cast(
                    FinalizedCaseManifest,
                    SimpleNamespace(reference=writer.references()[0]),
                ),
            )

        monkeypatch.setattr(suite_generation_module, "_finalize_cases", collide)

        # When: suite generation reaches the deferred-manifest boundary
        # Then: collision with any earlier content object is refused
        with pytest.raises(CanonicalReferenceError, match="collided"):
            generate_authenticated_suite(
                source_root=Path(),
                reference_revision="1" * 40,
                runtime_attestation_payload=b"authenticated-runtime-wrapper",
            )

    @pytest.mark.parametrize(
        ("distortion", "message"),
        (("not-last", "final emitted"), ("extra-prior", "output closure")),
        ids=("not-last", "extra-prior"),
    )
    def test_should_refuse_distorted_final_emission_closure(
        self, distortion: str, message: str, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: otherwise valid fast assembly with a distorted final emission inventory
        _install_fast_case_assembly(monkeypatch)

        def writer_factory(identity: GenerationIdentity) -> SuiteObjectWriter:
            writer = SuiteObjectWriter(identity)
            exact_order = writer.emission_order

            def distorted_order() -> tuple[str, ...]:
                order = exact_order()
                if any(reference.role == "suite_manifest" for reference in writer.references()):
                    return (*order, "extra") if distortion == "not-last" else ("extra", *order)
                return order

            monkeypatch.setattr(writer, "emission_order", distorted_order)
            return writer

        monkeypatch.setattr(suite_generation_module, "SuiteObjectWriter", writer_factory)

        # When: suite generation authenticates its final ordering and closure
        # Then: the selected distortion is refused
        with pytest.raises(CanonicalReferenceError, match=message):
            generate_authenticated_suite(
                source_root=Path(),
                reference_revision="1" * 40,
                runtime_attestation_payload=b"authenticated-runtime-wrapper",
            )

    def test_should_refuse_ordinary_objects_as_scratch_replays(self) -> None:
        # Given: two ordinary objects without generated-suite identity
        # When: byte-clean replay comparison is requested
        # Then: exact suite containers are required
        with pytest.raises(CanonicalReferenceError, match="exact generated suites"):
            verify_byte_clean_replay(cast(GeneratedSuite, object()), cast(GeneratedSuite, object()))
