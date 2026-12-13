"""Stored-value projection/control checks; no model execution or calibration admission."""

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.artifacts.content_store import ContentObjectIdentity
from kamerton_canonical.runner.tolerance_evidence.tolerance_calibration_controls import (
    evaluate_stored_calibration_controls,
)
from kamerton_canonical.runner.tolerance_evidence.tolerance_collection_records import (
    CollectedTolerancePhase,
)
from kamerton_canonical.runner.tolerance_evidence.tolerance_projection import (
    JoinedProjectionRole,
    ProjectionIdentity,
    join_collected_role,
    project_numeric_role,
    project_numeric_roles,
)
from kamerton_canonical.runner.tolerance_evidence.tolerance_variants import proposed_bfloat16_count
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack
from tests.tolerance.test_tolerance_comparison import _asset
from witnesses.pytorch_lifecycle.pytorch_lifecycle_transport import collected_payload
from witnesses.tolerance_calibration.tolerance_projection import (
    generate_numeric_projection,
    write_numeric_projection,
)

_IDENTITY: ProjectionIdentity = (
    "probe_case",
    "probe_roster",
    "bf16",
    "phase01",
    "graph",
    "input_projection.weight",
)
_NAME = _IDENTITY[5]
_CENTER = ((1.0, 2.0), (3.0, 4.0))
_MAXIMUM_ERROR = 0.25
_MAXIMUM_RMS = 0.125
_LIMIT = 0.1375


def _fp32(values: tuple[tuple[float, ...], ...], name: str = _NAME) -> TensorRecord:
    value = np.asarray(values, dtype="<f4")
    return TensorRecord(
        name=name, dtype=TensorDType.FP32, shape=value.shape, payload=value.tobytes()
    )


def _joined() -> JoinedProjectionRole:
    center = _fp32(_CENTER)
    variants: tuple[tuple[Literal["A", "P", "F", "T", "H2"], TensorRecord], ...] = (
        ("A", _fp32(((1.125, 2.0), (3.0, 4.0)))),
        ("P", _fp32(((1.0, 2.0), (3.0, 3.75)))),
        ("F", center),
        ("T", center),
    )
    phases = tuple(
        CollectedTolerancePhase(
            profile=profile,
            phase_id=_IDENTITY[3],
            families=(("graph", (record,)),),
            input_sha256s=(("configuration", "b" * 64),),
        )
        for profile, record in (*variants, ("H2", center))
    )
    return join_collected_role(_IDENTITY, center, center, phases)


def test_should_derive_existing_tensor_and_row_laws_when_joined_stores_are_supplied() -> None:
    # Given: tiny synthetic C/H1/H2 and the actual collector DTO's ordered A/P/F stores.
    role = _joined()
    # When: only the pure projection is evaluated.
    result = project_numeric_role(role)
    # Then: whole-tensor and independent row laws retain their different denominators.
    assert result.allowance is not None
    assert result.allowance.maximum_rms_error == _MAXIMUM_RMS
    assert result.allowance.maximum_store_error == _MAXIMUM_ERROR
    assert result.allowance.limit == _LIMIT
    assert tuple(bound.maximum_profile_rms_error for bound in result.row_bounds) == (
        _MAXIMUM_RMS * math.sqrt(0.5),
        _MAXIMUM_ERROR * math.sqrt(0.5),
    )
    assert result.baseline_distance.within_specified_criterion
    assert result.records[0][1].payload == role.canonical.payload


def test_should_leave_counts_and_controls_unavailable_when_bf16_words_are_projected() -> None:
    # Given: explicit raw BF16 word differences, not captured control outcomes or asset counts.
    def stored(words: tuple[int, ...]) -> TensorRecord:
        return TensorRecord(
            name="activation",
            dtype=TensorDType.BF16,
            shape=(len(words),),
            payload=np.asarray(words, dtype="<u2").tobytes(),
        )

    center = stored((0x3F80, 0x4000, 0x4040, 0x4080))
    identity: ProjectionIdentity = (*_IDENTITY[:4], "graph", "activation")
    role = JoinedProjectionRole(
        identity,
        center,
        center,
        center,
        (
            ("A", stored((0x3F81, 0x4000, 0x4040, 0x4080))),
            ("P", center),
            ("F", stored((0x3F81, 0x4001, 0x4040, 0x4080))),
            ("T", center),
        ),
    )
    # When: the candidate data bundle is constructed.
    generated = generate_numeric_projection((identity,), (role,))
    report = json.loads(generated.bundle.snapshot()[generated.report_reference.path])
    row = report["rows"][0]
    # Then: descriptive differences never fabricate a permitted count, control pass or admission.
    assert row["bf16_variant_mismatch_counts"] == [1, 0, 2, 0]
    assert row["permitted_count"] is None
    assert row["control_screen_met"] is None
    assert row["control_evidence_status"] == "unavailable"
    assert row["admission_status"] == "not_admitted"
    assert "owning_asset_permitted_count_and_current_count_admission" in row["unavailable_evidence"]
    assert report["status"] == "derived/not_admitted"


def test_should_preserve_exact_rails_when_zero_or_cohort_stores_are_projected() -> None:
    # Given: an exact-zero tensor and a cohort product with a deliberately unequal variant.
    zero = _fp32(((0.0, 0.0), (0.0, 0.0)))
    role = replace(
        _joined(),
        canonical=zero,
        center=zero,
        crosscheck=zero,
        profiles=(("A", zero), ("P", zero), ("F", zero), ("T", zero)),
    )
    cohort = replace(_joined(), identity=(*_IDENTITY[:4], "cohort", _NAME))
    # When: the same projection derives data for both independent rails.
    zero_result = project_numeric_role(role)
    cohort_result = project_numeric_role(cohort)
    # Then: zero has no invented floor and cohort differences cannot earn a normwise allowance.
    assert zero_result.exact_kind == "zero"
    assert zero_result.allowance is not None
    assert zero_result.allowance.limit == 0
    assert cohort_result.exact_kind == "cohort"
    assert cohort_result.allowance is None
    assert cohort_result.exact_profile_stores_equal is False


@pytest.mark.parametrize(
    "fault",
    ("order", "shape", "dtype", "name", "nonfinite"),
    ids=("order", "shape", "dtype", "name", "nonfinite"),
)
def test_should_refuse_unjoined_or_nonfinite_stores_when_numeric_projection_is_requested(
    fault: str,
) -> None:
    # Given: one deliberately invalid join, with all other tiny stores unchanged.
    role = _joined()
    bad_records = {
        "shape": _fp32(((1.0,), (2.0,))),
        "dtype": TensorRecord(name=_NAME, dtype=TensorDType.BF16, shape=(2, 2), payload=b"\0" * 8),
        "name": _fp32(_CENTER, "other"),
        "nonfinite": _fp32(((float("nan"), 2.0), (3.0, 4.0))),
    }
    if fault == "order":
        role = replace(role, profiles=tuple(reversed(role.profiles)))
        message = "ordered A/P/F"
    else:
        role = replace(role, profiles=(("A", bad_records[fault]), *role.profiles[1:]))
        message = "non-finite|finite" if fault == "nonfinite" else "join differs"
    # When: the invalid stored-value join reaches the pure projection.
    # Then: refusal prevents any bundle publication or admission assertion.
    with pytest.raises(CanonicalReferenceError, match=message):
        project_numeric_role(role)


@pytest.mark.parametrize(
    "fault", ("missing", "duplicate", "foreign"), ids=("missing", "duplicate", "foreign")
)
def test_should_refuse_incomplete_declared_coverage_when_projection_inputs_are_selected(
    fault: str,
) -> None:
    # Given: externally declared exact identities, not a hard-coded calibration denominator.
    role = _joined()
    inputs = {
        "missing": (),
        "duplicate": (role, role),
        "foreign": (replace(role, identity=("c" * 64, *_IDENTITY[1:])),),
    }[fault]
    # When: exact declared coverage is checked before numeric projection.
    # Then: neither omission, duplicate nor substitution is silently normalized.
    with pytest.raises(CanonicalReferenceError, match="coverage differs"):
        project_numeric_roles((_IDENTITY,), inputs)


def test_should_refuse_missing_collector_profiles_when_exact_dto_join_is_requested() -> None:
    # Given: no A/P/F/H2 record for the declared phase.
    record = _fp32(_CENTER)
    # When: the missing reference phase is joined to the declared identity.
    # Then: no missing reference profile can be manufactured.
    with pytest.raises(CanonicalReferenceError, match="profile coverage differs"):
        join_collected_role(_IDENTITY, record, record, ())


def test_should_retain_actual_inputs_deterministically_when_new_cas_bundle_is_published(
    tmp_path: Path,
) -> None:
    # Given: synthetic records and an absent output destination.
    role = _joined()
    output = tmp_path / "projection"
    generated = generate_numeric_projection((_IDENTITY,), (role,))
    # When: the pure writer publishes once through the existing CAS owner.
    reference = write_numeric_projection((_IDENTITY,), (role,), output)
    report = json.loads((output / reference.path).read_bytes())
    # Then: all six exact input payloads remain replayable and an existing output is refused.
    assert reference == generated.report_reference
    generated.bundle.check(output)
    for label, record in project_numeric_role(role).records:
        retained = report["rows"][0]["records"][label]
        assert (output / retained["path"]).read_bytes() == encode_tensorpack((record,))
    with pytest.raises(ValueError, match="destination must be absent"):
        write_numeric_projection((_IDENTITY,), (role,), output)


def test_should_retain_control_gaps_when_fixed_localized_corruption_is_inadequate() -> None:
    # Given: the pre-registered median 1.05 recipe and a synthetic large profile spread.
    role = project_numeric_role(_joined())
    # When: fixed controls are evaluated without changing the already determined allowance.
    result = evaluate_stored_calibration_controls(role, owner=None, count=None, pre_round=None)
    localized = next(
        value for value in result.controls if value.label == "localized_median_factor1.05"
    )
    # Then: the ineffective specimen remains explicit no-evidence, never a qualification pass.
    assert result.positive.passed
    assert result.median_nonzero_flat_index == 1
    assert result.elementwise_limit == 1.10 * _MAXIMUM_ERROR
    assert result.coverage_5pct == 0.0
    assert not result.admitted_under_16x_margin
    assert not result.admitted_under_1p1x_indicator
    assert localized.candidate.payload != dict(role.records)["C"].payload
    assert not localized.adequate_localized
    assert localized.qualification == "no_evidence/inadequate-localized"
    assert tuple(value.label for value in result.controls) == (
        "double",
        "zero",
        "sign_flip",
        "localized_median_factor1.05",
    )


def test_should_replay_exact_fixed_specimen_when_existing_control_inputs_are_supplied() -> None:
    # Given: an explicit fixed specimen, distinct from all three generic factor mutations.
    role = project_numeric_role(_joined())
    candidate = _fp32(((1.0, 2.0), (3.0, 3.0)))
    # When: only that original fixed control is replayed against the already fixed allowance.
    result = evaluate_stored_calibration_controls(
        role,
        owner=None,
        count=None,
        pre_round=None,
        fixed_specimens=(("original-fixed-specimen", candidate),),
    )
    # Then: no regenerated candidate, omitted label or extra generic specimen replaces it.
    assert len(result.controls) == 1
    assert result.controls[0].label == "original-fixed-specimen"
    assert result.controls[0].candidate == candidate
    assert not result.controls[0].diagnostic.passed


def test_should_preserve_exact_corruption_recipe_when_zero_and_cohort_controls_are_run() -> None:
    # Given: exact-zero and cohort FP32 stores whose prescribed negative flips only one word.
    zero = _fp32(((0.0, 0.0), (0.0, 0.0)))
    joined = replace(
        _joined(),
        canonical=zero,
        center=zero,
        crosscheck=zero,
        profiles=(("A", zero), ("P", zero), ("F", zero), ("T", zero)),
    )
    for role in (
        project_numeric_role(joined),
        project_numeric_role(replace(_joined(), identity=(*_IDENTITY[:4], "cohort", _NAME))),
    ):
        # When: the unchanged fixed exact-field specimen is checked.
        result = evaluate_stored_calibration_controls(role, owner=None, count=None, pre_round=None)
        control = result.controls[0]
        # Then: candidate bits are retained and the exact predicate cannot be rescued by RMS.
        assert len(result.controls) == 1
        assert control.candidate.payload[4:] == dict(role.records)["C"].payload[4:]
        assert control.candidate.payload[:4] != dict(role.records)["C"].payload[:4]
        assert not control.diagnostic.passed
        assert control.qualification == "rejected"


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("absent", id="absent"),
        pytest.param("does-not-close", id="does-not-close"),
        pytest.param("wrong-shape", id="wrong-shape"),
    ],
)
def test_should_refuse_missing_or_unbound_pre_round_when_full_store_control_is_required(
    fault: str,
) -> None:
    # Given: explicit BF16 stores plus their real analytic test owner, without measured evidence.
    owner = _asset(bf16=True).comparisons[0]
    record = TensorRecord(
        name="tensor",
        dtype=TensorDType.BF16,
        shape=(2,),
        payload=np.asarray((0x3F80, 0x3F80), dtype="<u2").tobytes(),
    )
    identity: ProjectionIdentity = (*_IDENTITY[:4], "graph", record.name)
    joined = JoinedProjectionRole(
        identity,
        record,
        record,
        record,
        tuple((profile, record) for profile in ("A", "P", "F", "T")),
    )
    codes = np.frombuffer(record.payload, dtype="<u2")
    count = proposed_bfloat16_count(owner, codes, dict.fromkeys(("A", "P", "F", "T"), codes))
    values = np.asarray((2.0, 2.0) if fault == "does-not-close" else (1.0, 1.0), dtype="<f8")
    pre_round = (
        None
        if fault == "absent"
        else TensorRecord(
            name="tensor",
            dtype=TensorDType.FP64,
            shape=(1, 2) if fault == "wrong-shape" else (2,),
            payload=values.tobytes(),
        )
    )
    # When: required same-role FP64 provenance is absent or contradicts C.
    with pytest.raises(CanonicalReferenceError, match="pre-round"):
        # Then: no FP32 intermediate or invented full-store count result substitutes for it.
        evaluate_stored_calibration_controls(
            project_numeric_role(joined), owner=owner, count=count, pre_round=pre_round
        )


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("none", id="none"),
        pytest.param("mutation", id="mutation"),
        pytest.param("extent", id="extent"),
        pytest.param("symlink", id="symlink"),
        pytest.param("noncas", id="noncas"),
    ],
)
def test_should_authenticate_collected_bytes_before_materialization_when_cas_inputs_are_read(
    tmp_path: Path, fault: str
) -> None:
    # Given: a real CAS object whose expected identity is supplied independently of its contents.
    generated = generate_numeric_projection((_IDENTITY,), (_joined(),))
    root = tmp_path / "collection"
    generated.bundle.publish(root)
    reference = generated.report_reference
    path = root / reference.path
    original = path.read_bytes()
    if fault == "mutation":
        path.write_bytes(original + b" ")
    elif fault == "extent":
        reference = replace(reference, byte_count=reference.byte_count + 1)
    elif fault == "symlink":
        alternative = tmp_path / "same-bytes"
        alternative.write_bytes(original)
        path.unlink()
        path.symlink_to(alternative)
    elif fault == "noncas":
        reference = ContentObjectIdentity(
            "../same-bytes", len(original), hashlib.sha256(original).hexdigest()
        )
    # When: the actual persisted-input reader is used, without a model or source-identity fake.
    if fault == "none":
        # Then: the original exact bytes are returned, not a rebuilt or normalized document.
        assert collected_payload(root, reference) == original
    else:
        with pytest.raises(ValueError, match="collected calibration"):
            collected_payload(root, reference)
