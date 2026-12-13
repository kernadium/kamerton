from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.publication.cli import write_public_result
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    PublicResultValues,
    RunContextInput,
    TrainingResultRequest,
    build_run_context,
    load_public_result,
    public_forward_result_row,
    public_result_row,
    public_training_result_row,
)
from kamerton_benchmark.publication.public_rows.output_check import (
    forward_output_check,
    training_output_check,
)
from kamerton_benchmark.publication.public_rows.routes import (
    public_result_routes,
    registered_profiles,
    resolve_public_route,
)
from kamerton_benchmark.publication.public_rows.validation import (
    MACHINE_CLASSES,
    validate_public_result,
)

ROOT = Path(__file__).resolve().parents[4]
VERSION = (ROOT / "VERSION").read_text(encoding="ascii").strip()
EXPECTED_RANKED_ROUTE_COUNT = 19


_UNCHECKED_FORWARD = forward_output_check(
    outcome="not_checked", reason_code="no_reference_check_recorded", tolerance_status=None
)
_DID_NOT_RUN_FORWARD = forward_output_check(
    outcome="not_checked", reason_code="did_not_run", tolerance_status=None
)


def measured_values() -> PublicResultValues:
    return PublicResultValues(
        kamerton_version=VERSION,
        profile_id="diagnostic_network_1_batch1_existing_2a_streams",
        route_plan_id="cpp-hip-forward-session",
        operation="forward",
        median="123456.5",
        spread_range_over_median="0.01",
        repeat_count=8,
        output_check=_UNCHECKED_FORWARD,
    )


def measured_row() -> JsonObject:
    return public_result_row(measured_values(), root=ROOT)


def test_should_round_trip_only_closed_public_row_when_result_is_written(tmp_path: Path) -> None:
    # Given: a valid public preview row and an empty destination path.
    output = tmp_path / "public-result.json"
    row = measured_row()
    # When: the public row is written once and reloaded through the public validator.
    write_public_result(output, row, root=ROOT)
    # Then: only the closed public fields round-trip without local device identifiers.
    assert load_public_result(output, root=ROOT) == row
    assert json.loads(output.read_text(encoding="utf-8")) == row
    assert "device_id" not in output.read_text(encoding="utf-8")
    assert row["outcome"] == "preview"


def test_should_resolve_roster_in_canonical_order_when_public_route_roster_loads() -> None:
    # Given: the repository's active registered benchmark plans, route names, and anchors.
    # When: the public result route roster is resolved.
    routes = public_result_routes(ROOT)
    # Then: ranked routes keep family/name/CPU-before-GPU order, followed by unranked anchors.
    ranked = [route for route in routes if route.ranked]
    unranked = [route for route in routes if not route.ranked]
    assert len(ranked) == EXPECTED_RANKED_ROUTE_COUNT
    assert [route.plan_id for route in unranked] == ["pytorch_cpu_bf16", "pytorch_rocm_bf16"]
    assert ranked[0].engine_id == "dotnet_educational"
    assert ranked[-1].engine_id == "rust_optimized"
    jax = [route for route in ranked if route.engine_id == "python_jax"]
    assert [route.target for route in jax] == ["CPU", "GPU"]
    cpp = next(route for route in ranked if route.plan_id == "cpp-hip-forward-session")
    assert (cpp.engine_id, cpp.backend_id, cpp.provider_id) == (
        "cpp_hip",
        "rocm_hip",
        "hipblaslt",
    )


@pytest.mark.parametrize(
    ("path", "value", "expected_code", "expected_message"),
    [
        pytest.param(
            ("hostname",),
            "machine-7",
            "BENCH_SCHEMA_FIELDS",
            r"public result fields differ; missing=\[\], unknown=\['hostname'\]",
            id="top-level-hostname",
        ),
        pytest.param(
            ("route", "user"),
            "alice",
            "BENCH_SCHEMA_FIELDS",
            r"public route fields differ; missing=\[\], unknown=\['user'\]",
            id="nested-route-user",
        ),
        pytest.param(
            ("measurements", "nested"),
            {"path": "/secret"},
            "BENCH_SCHEMA_FIELDS",
            r"public measurements fields differ; missing=\[\], unknown=\['nested'\]",
            id="nested-measurement-path",
        ),
        pytest.param(
            ("run_context", "machine", "hostname"),
            "alice-laptop",
            "BENCH_SCHEMA_FIELDS",
            r"run context machine fields differ; missing=\[\], unknown=\['hostname'\]",
            id="nested-run-context-hostname",
        ),
        pytest.param(
            ("training_label",),
            "trained weights, not complete optimizer state",
            "BENCH_SCHEMA_FIELDS",
            r"public result fields differ; missing=\[\], unknown=\['training_label'\]",
            id="training-label-on-non-pytorch-row",
        ),
    ],
)
def test_should_reject_disallowed_fields_with_exact_error_when_validated(
    path: tuple[str, ...],
    value: JsonValue,
    expected_code: str,
    expected_message: str,
) -> None:
    # Given: a valid public row with one disallowed private, context, or label field injected.
    row = measured_row()
    target = row
    for field in path[:-1]:
        target = require_object(target[field], "test object")
    target[path[-1]] = value
    # When: the closed public validator checks the mutated row.
    # Then: validation fails closed with the exact expected code and message.
    with pytest.raises(BenchmarkError, match=expected_message) as caught:
        validate_public_result(row, root=ROOT)
    assert caught.value.code == expected_code


def test_should_emit_closed_reason_without_zero_when_result_is_missing() -> None:
    # Given: public result values with no median and reason code no_run.
    # When: the public row is constructed.
    row = public_result_row(
        PublicResultValues(
            kamerton_version=VERSION,
            profile_id="diagnostic_network_1_batch1_existing_2a_streams",
            route_plan_id="cpp-hip-forward-session",
            operation="forward",
            median=None,
            spread_range_over_median=None,
            repeat_count=0,
            output_check=_DID_NOT_RUN_FORWARD,
            not_run_reason="no_run",
        ),
        root=ROOT,
    )
    # Then: the row records did_not_run with a closed reason code instead of a synthetic zero.
    assert row["outcome"] == "did_not_run"
    assert row["measurements"] == {"reason_code": "no_run"}


def test_should_distinguish_ran_unusable_when_outcome_is_not_did_not_run() -> None:
    # Given: ran_unusable rows with closed failed-check codes and a did_not_run row with one.
    # When: public rows are constructed for ran_unusable failed checks and did_not_run.
    for code in (
        "measurement_unavailable",
        "failed_machine_fitness",
        "failed_warmup_stability",
        "failed_precision",
        "failed_plan_limits",
        "failed_checks",
    ):
        row = public_result_row(
            PublicResultValues(
                kamerton_version=VERSION,
                profile_id="diagnostic_network_1_batch1_existing_2a_streams",
                route_plan_id="cpp-hip-forward-session",
                operation="forward",
                median=None,
                spread_range_over_median=None,
                repeat_count=0,
                output_check=_UNCHECKED_FORWARD,
                not_run_reason=code,
                outcome="ran_unusable",
            ),
            root=ROOT,
        )
        # Then: ran_unusable carries only the closed reason code with no measurement numbers.
        assert row["outcome"] == "ran_unusable"
        assert row["measurements"] == {"reason_code": code}
    with pytest.raises(BenchmarkError, match="unknown did-not-run reason code"):
        public_result_row(
            PublicResultValues(
                kamerton_version=VERSION,
                profile_id="diagnostic_network_1_batch1_existing_2a_streams",
                route_plan_id="cpp-hip-forward-session",
                operation="forward",
                median=None,
                spread_range_over_median=None,
                repeat_count=0,
                output_check=_DID_NOT_RUN_FORWARD,
                not_run_reason="failed_precision",
                outcome="did_not_run",
            ),
            root=ROOT,
        )


def test_should_export_no_run_reason_when_forward_bundle_is_missing() -> None:
    # Given: a forward public export request with no result bundle.
    # When: the forward row is exported.
    row = public_forward_result_row(
        ForwardResultRequest(
            root=ROOT,
            profile_id="diagnostic_network_1_batch1_existing_2a_streams",
            route_plan_id="cpp-hip-forward-session",
            bundle=None,
        )
    )
    # Then: the exported row reports did_not_run with reason_code no_run and unrecorded command.
    assert row["outcome"] == "did_not_run"
    assert row["measurements"] == {"reason_code": "no_run"}
    assert require_object(row["run_context"], "run context")["command"] == {
        "status": "not_recorded",
        "template_id": None,
    }


def test_should_omit_pytorch_label_when_non_pytorch_training_row_is_built() -> None:
    # Given: a ranked C++ HIP training result row.
    # When: the public row is projected.
    row = public_result_row(
        PublicResultValues(
            kamerton_version=VERSION,
            profile_id="network_1_batch1_adamw32",
            route_plan_id="cpp-hip-forward-session",
            operation="ordinary_train_session_completed_work_v1",
            median="3456",
            spread_range_over_median="0.02",
            repeat_count=8,
            output_check=training_output_check(),
            unit="ns/training-step",
        ),
        root=ROOT,
    )
    # Then: the unranked PyTorch training label is absent.
    assert "training_label" not in row


def test_should_export_no_run_reason_when_training_bundle_is_missing() -> None:
    # Given: a training public export request with no result bundle.
    # When: the training row is exported.
    row = public_training_result_row(
        TrainingResultRequest(ROOT, None, "cpp-hip", "network_1_batch1_adamw32")
    )
    # Then: the exported row reports did_not_run with reason_code no_run.
    assert row["outcome"] == "did_not_run"
    assert row["measurements"] == {"reason_code": "no_run"}


def test_should_reject_unreviewed_measurement_unit_when_validated() -> None:
    # Given: a public row whose measurement unit is replaced with milliseconds.
    row = measured_row()
    require_object(row["measurements"], "measurements")["unit"] = "milliseconds"
    # When: the public validator checks the mutated row.
    # Then: validation fails closed with exact code and message.
    with pytest.raises(BenchmarkError, match="measurement unit is not reviewed") as caught:
        validate_public_result(row, root=ROOT)
    assert caught.value.code == "BENCH_PUBLIC_RESULT"


def test_should_reject_unregistered_profile_id_when_validated() -> None:
    # Given: a public row whose profile_id is not in the committed profiles.
    row = measured_row()
    row["profile_id"] = "network-1-user-path"
    # When: the public validator checks the mutated row.
    # Then: validation fails closed with exact code and message.
    with pytest.raises(BenchmarkError, match="profile id is not registered") as caught:
        validate_public_result(row, root=ROOT)
    assert caught.value.code == "BENCH_PUBLIC_RESULT"


def test_should_reject_local_version_label_when_runtime_version_has_plus_suffix() -> None:
    # Given: a public row whose runtime version carries a local host label after '+'.
    row = measured_row()
    context = require_object(row["run_context"], "run context")
    context["runtime"] = {
        "status": "recorded",
        "id": "cpp_hip",
        "version": "2.9.0+aliceslaptop",
        "mode": "native",
    }
    # When: the public validator checks the row.
    # Then: validation refuses the local version label with exact code and message.
    with pytest.raises(
        BenchmarkError, match="runtime version is not a public version token"
    ) as caught:
        validate_public_result(row, root=ROOT)
    assert caught.value.code == "BENCH_PUBLIC_RESULT"


def test_should_allow_not_applicable_runtime_when_route_is_not_pytorch() -> None:
    # Given: a non-PyTorch row and a PyTorch row with runtime.status set to not_applicable.
    non_pytorch = measured_row()
    require_object(non_pytorch["run_context"], "run context")["runtime"] = {
        "status": "not_applicable",
        "id": None,
        "version": None,
        "mode": None,
    }
    pytorch = public_result_row(
        PublicResultValues(
            kamerton_version=VERSION,
            profile_id="diagnostic_network_2_batch1_existing_2a_streams",
            route_plan_id="pytorch_cpu_bf16",
            operation="forward",
            median="100.0",
            spread_range_over_median="0.01",
            repeat_count=8,
            output_check=_UNCHECKED_FORWARD,
        ),
        root=ROOT,
    )
    require_object(pytorch["run_context"], "run context")["runtime"] = {
        "status": "not_applicable",
        "id": None,
        "version": None,
        "mode": None,
    }
    # When: the public validator validates both rows.
    # Then: non-PyTorch accepts not_applicable while PyTorch fails closed.
    assert validate_public_result(non_pytorch, root=ROOT) == non_pytorch
    with pytest.raises(BenchmarkError, match="runtime is required for PyTorch routes") as caught:
        validate_public_result(pytorch, root=ROOT)
    assert caught.value.code == "BENCH_PUBLIC_RESULT"


def test_should_fail_closed_when_anchor_plan_timing_path_or_profile_is_invalid(
    tmp_path: Path,
) -> None:
    # Given: a copied benchmark tree where an anchor plan, timing path, or profile is corrupted.
    root = tmp_path / "repo"
    shutil.copytree(ROOT / "benchmarks", root / "benchmarks")
    shutil.copy2(ROOT / "VERSION", root / "VERSION")
    gpu_anchor = root / "benchmarks/plans/comparison-anchors/pytorch_rocm_bf16.json"
    saved_anchor = gpu_anchor.read_bytes()
    definition_path = root / "benchmarks/benchmark-definition.json"
    # When: anchor deletion, an out-of-roster timing_plans entry, and a bad profile are checked.
    gpu_anchor.unlink()
    with pytest.raises(BenchmarkError, match="missing comparison anchor plan file") as missing_err:
        public_result_routes(root)
    gpu_anchor.write_bytes(saved_anchor)
    definition = load_json(definition_path, "definition")
    timing_plans = definition["timing_plans"]
    assert isinstance(timing_plans, list)
    timing_plans.append({"path": "benchmarks/other.json", "sha256": "0" * 64})
    definition_path.write_bytes(canonical_json_bytes(definition))
    with pytest.raises(BenchmarkError, match="timing plan path is outside roster") as path_err:
        public_result_routes(root)
    (root / "benchmarks/profiles/network-1-batch1.json").write_text("{bad json", encoding="utf-8")
    with pytest.raises(BenchmarkError, match="diagnostic workload profile") as profile_err:
        registered_profiles(root)
    # Then: every fail-open mutation raises the exact expected BenchmarkError code.
    assert missing_err.value.code == "BENCH_PUBLIC_RESULT"
    assert path_err.value.code == "BENCH_PUBLIC_RESULT"
    assert profile_err.value.code == "BENCH_JSON_INVALID"


def test_should_cap_decimal_length_and_forbid_command_on_did_not_run_when_validated() -> None:
    # Given: rows with overlong median/spread decimals and a did_not_run row claiming a command.
    long_median = measured_row()
    require_object(long_median["measurements"], "measurements")["median"] = "1" * 41
    long_spread = measured_row()
    require_object(long_spread["measurements"], "measurements")["spread_range_over_median"] = (
        "0." + "1" * 40
    )
    did_not_run = public_forward_result_row(
        ForwardResultRequest(
            root=ROOT,
            profile_id="diagnostic_network_2_batch1_existing_2a_streams",
            route_plan_id="cpp-hip-forward-session",
            bundle=None,
        )
    )
    require_object(did_not_run["run_context"], "run context")["command"] = {
        "status": "recorded",
        "template_id": "preview_forward_network2_batch1_v1",
    }
    # When: the public validator checks each mutated row.
    # Then: overlong decimals and did_not_run recorded commands fail closed.
    for mutated, pattern in (
        (long_median, "measurement median must be bounded decimal text"),
        (long_spread, "measurement spread must be bounded decimal text"),
        (did_not_run, "did_not_run row cannot record an executed command"),
    ):
        with pytest.raises(BenchmarkError, match=pattern) as caught:
            validate_public_result(mutated, root=ROOT)
        assert caught.value.code == "BENCH_PUBLIC_RESULT"


def test_should_enforce_closed_machine_classes_and_documented_route_defects_when_validated() -> (
    None
):
    # Given: closed machine classes plus documented Mojo and Julia routes, while CubeCL carries no
    # blanket GPU-accuracy defect.
    lineage = load_json(ROOT / "tools/docs-site/data/engine-lineage.json", "engine lineage")
    cubecl_notes = " ".join(
        str(note)
        for note in require_array(
            require_object(require_object(lineage["engines"], "engines")["rust_cubecl"], "cubecl")[
                "source_notes"
            ],
            "source notes",
        )
    )
    assert "No proof of GPU accuracy" not in cubecl_notes
    # When: each reviewed machine class is validated and documented GPU routes review defects.
    for machine_class in sorted(MACHINE_CLASSES):
        row = measured_row()
        require_object(row["run_context"], "run context")["machine"] = {
            "status": "recorded",
            "class": machine_class,
            "power_mode": "balanced",
        }
        assert validate_public_result(row, root=ROOT) == row
    bad_class = measured_row()
    require_object(bad_class["run_context"], "run context")["machine"] = {
        "status": "recorded",
        "class": "phone",
        "power_mode": "balanced",
    }
    # Then: unknown classes, unpaired power-mode flags, and omitted route defects fail closed.
    for plan_id, expected_defect in (
        ("mojo-cpu-forward-session", "mojo_cpu_unpacked_8byte_slots"),
        ("julia-gpu-forward-session", "julia_reactant_gpu_xla_tuning_off_gfx1151"),
    ):
        route = resolve_public_route(ROOT, plan_id)
        reviewed = build_run_context(
            "forward",
            "diagnostic_network_2_batch1_existing_2a_streams",
            route,
            RunContextInput(
                machine_class="workstation",
                power_mode="performance",
                known_defects_reviewed=True,
                command_executed=True,
            ),
        )
        reviewed_row = public_result_row(
            PublicResultValues(
                kamerton_version=VERSION,
                profile_id="diagnostic_network_2_batch1_existing_2a_streams",
                route_plan_id=route.plan_id,
                operation="forward",
                median="250.0",
                spread_range_over_median="0.01",
                repeat_count=8,
                output_check=_UNCHECKED_FORWARD,
                run_context=reviewed,
            ),
            root=ROOT,
        )
        assert require_object(reviewed_row["run_context"], "run context")["known_defects"] == {
            "status": "reviewed",
            "ids": [expected_defect],
        }
        stripped = json.loads(json.dumps(reviewed_row))
        require_object(stripped["run_context"], "run context")["known_defects"] = {
            "status": "reviewed",
            "ids": [],
        }
        with pytest.raises(BenchmarkError, match="omit documented route defects"):
            validate_public_result(stripped, root=ROOT)
    with pytest.raises(BenchmarkError, match="reviewed machine class"):
        validate_public_result(bad_class, root=ROOT)
    with pytest.raises(BenchmarkError, match="must be supplied together"):
        build_run_context(
            "forward",
            "diagnostic_network_2_batch1_existing_2a_streams",
            resolve_public_route(ROOT, "rust-cubecl-hip-forward-session"),
            RunContextInput(power_mode="balanced"),
        )


def test_should_validate_source_tree_object_ids_with_closed_shape_when_validated() -> None:
    # Given: a public row defaulting source_tree to not_recorded plus SHA-1/SHA-256 and bad inputs.
    default_row = measured_row()
    assert require_object(default_row["run_context"], "run context")["source_tree"] == {
        "status": "not_recorded",
        "value": None,
    }
    route = resolve_public_route(ROOT, "cpp-hip-forward-session")
    # When: valid SHA-1/SHA-256 trees and malformed source_tree entries are validated.
    for tree_id in ("a" * 40, "b" * 64):
        row = public_result_row(
            PublicResultValues(
                kamerton_version=VERSION,
                profile_id="diagnostic_network_1_batch1_existing_2a_streams",
                route_plan_id=route.plan_id,
                operation="forward",
                median="123.5",
                spread_range_over_median="0.01",
                repeat_count=8,
                output_check=_UNCHECKED_FORWARD,
                run_context=build_run_context(
                    "forward",
                    "diagnostic_network_1_batch1_existing_2a_streams",
                    route,
                    RunContextInput(source_tree=tree_id, command_executed=True),
                ),
            ),
            root=ROOT,
        )
        assert require_object(row["run_context"], "run context")["source_tree"] == {
            "status": "recorded",
            "value": tree_id,
        }
    bad_cases: tuple[tuple[JsonObject, str, str], ...] = (
        (
            {"status": "recorded", "value": "A" * 40},
            "BENCH_PUBLIC_RESULT",
            "source tree is not a verified public object id",
        ),
        (
            {"status": "recorded", "value": "short"},
            "BENCH_PUBLIC_RESULT",
            "source tree is not a verified public object id",
        ),
        (
            {"status": "not_recorded", "value": "a" * 40},
            "BENCH_PUBLIC_RESULT",
            "source tree is not a verified public object id",
        ),
        (
            {"status": "recorded", "value": "a" * 40, "extra": "no"},
            "BENCH_SCHEMA_FIELDS",
            r"run context source tree fields differ; missing=\[\], unknown=\['extra'\]",
        ),
    )
    # Then: every malformed or extended source_tree entry fails closed.
    for bad_tree, expected_code, pattern in bad_cases:
        mutated = measured_row()
        require_object(mutated["run_context"], "run context")["source_tree"] = bad_tree
        with pytest.raises(BenchmarkError, match=pattern) as caught:
            validate_public_result(mutated, root=ROOT)
        assert caught.value.code == expected_code
    missing_tree = measured_row()
    del require_object(missing_tree["run_context"], "run context")["source_tree"]
    with pytest.raises(
        BenchmarkError, match=r"run context fields differ; missing=\['source_tree'\]"
    ) as missing_err:
        validate_public_result(missing_tree, root=ROOT)
    assert missing_err.value.code == "BENCH_SCHEMA_FIELDS"
