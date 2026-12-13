"""An ordinary comparator's reported capabilities must resolve in its retained family layout."""

from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark.comparison.route_authority import (
    verify_comparison_capability_registrations,
)
from kamerton_benchmark.forward_session.runtime_observation import _observation_capability_binding
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement.capability_answers import _verify_evidence_format
from kamerton_benchmark.measurement.measurement_admission import _capability_evidence
from kamerton_benchmark.storage.store import FileStore
from python_producer_source_test_support import stage_layout_input_tree

_LAYOUT = "spec/python-package-layout.json"
_ROOT = Path(__file__).resolve().parents[4]
_EXECUTION: JsonObject = {
    "engine_id": "python_pytorch",
    "backend_id": "pytorch",
    "provider_id": "torch",
}
_PROVIDER = "python_pytorch.pytorch.torch"


@pytest.mark.parametrize(
    "change",
    ("none", "producer", "producer-and-claim", "missing"),
    ids=("authentic", "changed-producer", "forged-claim", "absent"),
)
def test_should_bind_actual_producer_bytes_when_comparison_evidence_replays(
    tmp_path: Path, change: str
) -> None:
    # Given: the binding fixes the observed producer independently of the capability file.
    producer: JsonObject = {"toolchain": {"torch_version": "2.14.0+rocm10.1.0"}}
    observed = sha256_bytes(canonical_json_bytes(producer))
    binding: JsonObject = {"producer_identity_sha256": observed}
    evidence: JsonObject = {"schema": "kamerton.python_pytorch_capability_evidence/v1", **binding}
    if change in {"producer", "producer-and-claim"}:
        producer["toolchain"] = {"torch_version": "different runtime"}
    if change == "producer-and-claim":
        evidence["producer_identity_sha256"] = sha256_bytes(canonical_json_bytes(producer))
    if change != "missing":
        evidence["producer"] = producer
    evidence["assessment_identity"] = sha256_bytes(canonical_json_bytes(evidence))
    payload = canonical_json_bytes(evidence)
    path = tmp_path / "capability.json"
    path.write_bytes(payload)
    output: JsonObject = {"byte_count": str(len(payload)), "sha256": sha256_bytes(payload)}

    # When: read the retained bytes and apply the selected route's evidence contract.
    def replay() -> None:
        retained = _capability_evidence(path, output, binding)
        _verify_evidence_format(retained, _EXECUTION, _PROVIDER)

    # Then: correct outer hashes cannot bless changed, absent or self-declared origin.
    if change == "none":
        replay()
    else:
        with pytest.raises(BenchmarkError, match="capability producer"):
            replay()


def _retained_layout(bundle: Path, layout: JsonObject) -> JsonObject:
    path = bundle / "route-inputs" / _LAYOUT
    path.parent.mkdir(parents=True)
    payload = canonical_json_bytes(layout)
    path.write_bytes(payload)
    return {"layout": {"path": _LAYOUT, "sha256": sha256_bytes(payload)}}


def _answers() -> list[JsonObject]:
    # Eager storage and device observations are claimed; acceleration has no vendor trace.
    answers: list[JsonObject] = [
        {
            "predicate_id": f"{_PROVIDER}.{name}",
            "predicate_value": True,
            "evidence_reference": {"provenance_class": "runtime_query"},
        }
        for name in ("bf16.type_present", "fp32.type_present", "target_identity_observed")
    ]
    answers.extend(
        {
            "predicate_id": f"{_PROVIDER}.{dtype}.{kind}",
            "predicate_value": "not_claimed",
            "missing_proof": "no instruction trace",
        }
        for dtype in ("bf16", "fp32")
        for kind in ("library_accelerated", "native_matrix_core_on_this_device")
    )
    return answers


def test_should_preserve_unknown_answers_when_joining_observations_to_the_registry(
    tmp_path: Path,
) -> None:
    # Given: the actual shipping layout and a mix of evidenced and explicitly unclaimed answers.
    binding = _retained_layout(tmp_path, load_json(_ROOT / _LAYOUT, "Python layout"))
    answers = _answers()
    before = canonical_json_bytes({"predicate_rows": [*answers]})
    # When: the same reader used for admission and replay joins the immutable registration.
    verify_comparison_capability_registrations(
        tmp_path, binding, {"predicate_rows": [*answers]}, _EXECUTION
    )
    # Then: joining the registration cannot promote an unknown answer to false or true.
    assert canonical_json_bytes({"predicate_rows": [*answers]}) == before


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "extra",
        "duplicate",
        "route",
        "wrong-proof",
        "target-false",
        "missing-from-both",
        "duplicate-registration",
        "wrong-dtype",
    ],
    ids=(
        "missing",
        "extra",
        "duplicate",
        "route",
        "proof",
        "target",
        "both-missing",
        "registry",
        "dtype",
    ),
)
def test_should_reject_answers_when_their_registration_is_incomplete_or_inconsistent(
    tmp_path: Path, fault: str
) -> None:
    # Given: alter just the registration, the answer, their relationship, or the retained digest.
    layout = load_json(_ROOT / _LAYOUT, "Python layout")
    anchor = require_object(require_array(layout["comparison_anchors"], "anchors")[0], "anchor")
    records = require_array(anchor["capability_predicate_registrations"], "registrations")
    answers = _answers()
    match fault:
        case "missing":
            answers.pop()
        case "extra":
            answers.append({**answers[0], "predicate_id": f"{_PROVIDER}.extra"})
        case "duplicate":
            answers.append(answers[0])
        case "route":
            answers[0]["predicate_id"] = "python_jax.pytorch.torch.bf16.type_present"
        case "wrong-proof":
            answers[0]["evidence_reference"] = {"provenance_class": "compile_target"}
        case "target-false":
            answers[2]["predicate_value"] = False
        case "missing-from-both":
            target = answers.pop(2)["predicate_id"]
            records[:] = [
                row
                for row in records
                if require_object(row, "registration")["predicate_id"] != target
            ]
        case "duplicate-registration":
            records.append(records[0])
        case "wrong-dtype":
            require_object(records[0], "registration")["dtype"] = None
    binding = _retained_layout(tmp_path, layout)
    # When: check the retained registration against the reported answers.
    # Then: a matching provider prefix alone cannot establish registration.
    with pytest.raises(BenchmarkError, match=r"registered|registration|identity"):
        verify_comparison_capability_registrations(
            tmp_path, binding, {"predicate_rows": [*answers]}, _EXECUTION
        )


def test_should_reject_the_registry_when_its_digest_differs(tmp_path: Path) -> None:
    # Given: every predicate is correct but the retained file is not the one this run bound.
    binding = _retained_layout(tmp_path, load_json(_ROOT / _LAYOUT, "Python layout"))
    require_object(binding["layout"], "layout")["sha256"] = "0" * 64
    # When: replay checks the registry.
    # Then: it refuses the digest mismatch before considering an answer.
    with pytest.raises(BenchmarkError, match="layout identity"):
        verify_comparison_capability_registrations(
            tmp_path, binding, {"predicate_rows": [*_answers()]}, _EXECUTION
        )


def test_should_bind_only_the_consumed_layout_when_replaying_runtime_observations(
    tmp_path: Path,
) -> None:
    # Given: a real input tree and a working copy whose layout was changed after capture.
    root = tmp_path / "repository"
    layout_file = root / _LAYOUT
    original = (_ROOT / _LAYOUT).read_bytes()
    tree = stage_layout_input_tree(root, _LAYOUT, original)
    identity: JsonObject = {
        "engine_id": "python_pytorch",
        "source_tree": tree,
        "source_input_paths": [_LAYOUT],
    }
    producer: JsonObject = {"source": {"tree": tree}}
    layout_file.write_bytes(b"{}")
    bundle = tmp_path / "startup"
    bundle.mkdir()
    # When: startup records a sparse capability binding; replay reconstructs it without writing.
    with closing(FileStore(bundle)) as store:
        binding = _observation_capability_binding(root, identity, producer, retain_in=store)
    assert binding == _observation_capability_binding(root, identity, producer)
    retained = bundle / "route-inputs" / _LAYOUT
    assert retained.read_bytes() == original
    answers: JsonObject = {"predicate_rows": [*_answers()]}
    verify_comparison_capability_registrations(bundle, binding, answers, _EXECUTION)
    # Then: neither altered retained bytes nor an unconsumed input can authorize a capability.
    retained.write_bytes(b"{}")
    with pytest.raises(BenchmarkError, match="layout identity"):
        verify_comparison_capability_registrations(bundle, binding, answers, _EXECUTION)
    with pytest.raises(BenchmarkError, match="outside the observed source"):
        _observation_capability_binding(root, {**identity, "source_input_paths": []}, producer)
    with pytest.raises(BenchmarkError, match="missing from observed source tree"):
        _observation_capability_binding(root, {**identity, "source_tree": "f" * 40}, producer)
    assert _observation_capability_binding(root, {"engine_id": "python_jax"}, producer) == {
        "producer_identity_sha256": sha256_bytes(canonical_json_bytes(producer))
    }
