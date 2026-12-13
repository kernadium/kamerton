"""Unit controls for unranked benchmarks/comparison-anchors.json admission and rendering."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, JsonValue
from kamerton_benchmark.preview.comparison_anchors import (
    COMPARISON_ANCHOR_ERROR,
    COMPARISON_ANCHORS_PATH,
    COMPARISON_ANCHORS_SCHEMA,
    UNRANKED_ANCHOR_CAVEAT,
    comparison_anchor_routes,
    comparison_anchor_rows,
    load_comparison_anchors,
    verify_anchors_disjoint_from_ranked_routes,
)
from kamerton_benchmark.preview.preview_page import (
    build_preview_page,
)
from kamerton_benchmark.preview.preview_routes import Route, registered_routes
from kamerton_benchmark.storage.store import FileStore

from preview.preview_page_support import (
    COMPLETE,
    NETWORK_1,
    SOURCE_ROOT,
    create_preview_repository,
    record_jobs,
    write_json,
)

_EXPECTED_COMMITTED_CONFIGS = (
    ("pytorch_cpu_fp32", "cpu", "CPU", "fp32", "eager"),
    ("pytorch_cpu_bf16", "cpu", "CPU", "bf16", "eager"),
    ("pytorch_rocm_fp32", "rocm", "GPU", "fp32", "eager"),
    ("pytorch_rocm_bf16", "rocm", "GPU", "bf16", "eager"),
)


def _valid_document() -> JsonObject:
    return {
        "schema": COMPARISON_ANCHORS_SCHEMA,
        "anchors": [
            {
                "engine_id": "python_pytorch",
                "backend_id": "pytorch",
                "provider_id": "torch",
                "name": "PyTorch",
                "ranked": False,
                "configurations": [
                    {
                        "configuration_id": "pytorch_cpu_fp32",
                        "target_id": "cpu",
                        "compute_dtype": "fp32",
                        "execution_mode": "eager",
                    },
                    {
                        "configuration_id": "pytorch_cpu_bf16",
                        "target_id": "cpu",
                        "compute_dtype": "bf16",
                        "execution_mode": "eager",
                    },
                    {
                        "configuration_id": "pytorch_rocm_fp32",
                        "target_id": "rocm",
                        "compute_dtype": "fp32",
                        "execution_mode": "eager",
                    },
                    {
                        "configuration_id": "pytorch_rocm_bf16",
                        "target_id": "rocm",
                        "compute_dtype": "bf16",
                        "execution_mode": "eager",
                    },
                ],
            }
        ],
    }


def _anchors_list(document: JsonObject) -> list[JsonObject]:
    return cast(list[JsonObject], document["anchors"])


def _configs_list(document: JsonObject) -> list[JsonObject]:
    return cast(list[JsonObject], _anchors_list(document)[0]["configurations"])


def _duplicate_across_anchors(document: JsonObject) -> None:
    second = copy.deepcopy(_anchors_list(document)[0])
    second["engine_id"] = "python_other"
    second["name"] = "Other"
    _anchors_list(document).append(second)


def _duplicate_engine(document: JsonObject) -> None:
    second = copy.deepcopy(_anchors_list(document)[0])
    for cfg in cast(list[JsonObject], second["configurations"]):
        cfg["configuration_id"] = f"{cfg['configuration_id']}_dup"
    _anchors_list(document).append(second)


type _Mutator = Callable[[JsonObject], None]


def _set_doc(field: str, value: JsonValue) -> _Mutator:
    def _mutate(doc: JsonObject) -> None:
        doc[field] = value

    return _mutate


def _set_anchor(field: str, value: JsonValue) -> _Mutator:
    def _mutate(doc: JsonObject) -> None:
        _anchors_list(doc)[0][field] = value

    return _mutate


def _set_cfg(field: str, value: JsonValue) -> _Mutator:
    def _mutate(doc: JsonObject) -> None:
        _configs_list(doc)[0][field] = value

    return _mutate


def _dup_config_id(doc: JsonObject) -> None:
    _configs_list(doc)[1]["configuration_id"] = _configs_list(doc)[0]["configuration_id"]


def _dup_mode_tuple(doc: JsonObject) -> None:
    clone = copy.deepcopy(_configs_list(doc)[0])
    clone["configuration_id"] = "pytorch_cpu_fp32_duplicate"
    _configs_list(doc).append(clone)


_INVALID_MUTATIONS: dict[str, _Mutator] = {
    "wrong-schema": _set_doc("schema", "kamerton.benchmark-comparison-anchors/v99"),
    "unknown-top-field": _set_doc("extra", True),
    "empty-anchors": _set_doc("anchors", []),
    "ranked-true": _set_anchor("ranked", True),
    "ranked-string": _set_anchor("ranked", "false"),
    "ranked-zero": _set_anchor("ranked", 0),
    "unknown-anchor-field": _set_anchor("family", "Python"),
    "blank-name": _set_anchor("name", "   "),
    "empty-engine-id": _set_anchor("engine_id", ""),
    "empty-configurations": _set_anchor("configurations", []),
    "unknown-config-field": _set_cfg("extra", 1),
    "bad-execution-mode": _set_cfg("execution_mode", "jit"),
    "unsupported-compile-mode": _set_cfg("execution_mode", "compile"),
    "bad-target-id": _set_cfg("target_id", "cuda"),
    "bad-compute-dtype": _set_cfg("compute_dtype", "fp16"),
    "duplicate-config-id": _dup_config_id,
    "duplicate-config-id-across-anchors": _duplicate_across_anchors,
    "duplicate-mode-tuple": _dup_mode_tuple,
    "duplicate-engine-id": _duplicate_engine,
}


def test_should_load_committed_anchors_when_eager_routes_are_disjoint_from_ranked() -> None:
    # Given: the repository's committed comparison-anchors.json and ranked route-names.json.
    ranked_routes = registered_routes(SOURCE_ROOT)
    route_names = json.loads((SOURCE_ROOT / "benchmarks/route-names.json").read_bytes())

    # When: comparison anchors are loaded and checked against the ranked roster.
    anchors = load_comparison_anchors(SOURCE_ROOT)
    verify_anchors_disjoint_from_ranked_routes(anchors, ranked_routes)
    bf16_routes = comparison_anchor_routes(
        SOURCE_ROOT, compute_dtype="bf16", ranked_routes=ranked_routes
    )
    fp32_routes = comparison_anchor_routes(
        SOURCE_ROOT, compute_dtype="fp32", ranked_routes=ranked_routes
    )

    # Then: only the four executable PyTorch configs exist, unranked and disjoint.
    assert len(anchors) == 1
    anchor = anchors[0]
    assert (anchor.engine_id, anchor.backend_id, anchor.provider_id, anchor.name) == (
        "python_pytorch",
        "pytorch",
        "torch",
        "PyTorch",
    )
    assert anchor.ranked is False
    actual = tuple(
        (cfg.configuration_id, cfg.target_id, cfg.device, cfg.compute_dtype, cfg.execution_mode)
        for cfg in anchor.configurations
    )
    assert actual == _EXPECTED_COMMITTED_CONFIGS
    assert all(row["engine_id"] != "python_pytorch" for row in route_names["routes"])
    assert [
        (
            route.configuration_id,
            route.name,
            route.table_name,
            route.device,
            route.execution_mode,
            route.ranked,
        )
        for route in bf16_routes
    ] == [
        ("pytorch_cpu_bf16", "PyTorch", "PyTorch (eager)", "CPU", "eager", False),
        ("pytorch_rocm_bf16", "PyTorch", "PyTorch (eager)", "GPU", "eager", False),
    ]
    assert [
        (
            route.configuration_id,
            route.name,
            route.table_name,
            route.device,
            route.execution_mode,
            route.ranked,
        )
        for route in fp32_routes
    ] == [
        ("pytorch_cpu_fp32", "PyTorch", "PyTorch (eager)", "CPU", "eager", False),
        ("pytorch_rocm_fp32", "PyTorch", "PyTorch (eager)", "GPU", "eager", False),
    ]


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param("wrong-schema", id="wrong-schema"),
        pytest.param("unknown-top-field", id="unknown-top-field"),
        pytest.param("empty-anchors", id="empty-anchors"),
        pytest.param("ranked-true", id="ranked-true"),
        pytest.param("ranked-string", id="ranked-string"),
        pytest.param("ranked-zero", id="ranked-zero"),
        pytest.param("unknown-anchor-field", id="unknown-anchor-field"),
        pytest.param("blank-name", id="blank-name"),
        pytest.param("empty-engine-id", id="empty-engine-id"),
        pytest.param("empty-configurations", id="empty-configurations"),
        pytest.param("unknown-config-field", id="unknown-config-field"),
        pytest.param("bad-execution-mode", id="bad-execution-mode"),
        pytest.param("bad-target-id", id="bad-target-id"),
        pytest.param("bad-compute-dtype", id="bad-compute-dtype"),
        pytest.param("duplicate-config-id", id="duplicate-config-id"),
        pytest.param("duplicate-config-id-across-anchors", id="duplicate-config-id-across-anchors"),
        pytest.param("duplicate-mode-tuple", id="duplicate-mode-tuple"),
        pytest.param("duplicate-engine-id", id="duplicate-engine-id"),
    ],
)
def test_should_refuse_comparison_anchors_when_document_violates_contract(
    tmp_path: Path, kind: str
) -> None:
    # Given: a comparison-anchors document with one contract violation planted.
    document = _valid_document()
    _INVALID_MUTATIONS[kind](document)
    write_json(tmp_path / COMPARISON_ANCHORS_PATH, document)

    # When: the comparison-anchors reader validates the file.
    with pytest.raises(BenchmarkError) as refusal:
        load_comparison_anchors(tmp_path)

    # Then: validation fails closed with the exact expected refusal code.
    expected = {
        "unknown-top-field": "BENCH_SCHEMA_FIELDS",
        "unknown-anchor-field": "BENCH_SCHEMA_FIELDS",
        "unknown-config-field": "BENCH_SCHEMA_FIELDS",
        "empty-engine-id": "BENCH_SCHEMA_TYPE",
    }.get(kind, COMPARISON_ANCHOR_ERROR)
    assert refusal.value.code == expected


def test_should_refuse_comparison_anchors_when_file_missing_or_overlaps_ranked_routes(
    tmp_path: Path,
) -> None:
    # Given: a root without comparison-anchors.json, then one whose anchor matches a ranked engine.
    with pytest.raises(BenchmarkError) as missing:
        load_comparison_anchors(tmp_path)
    assert missing.value.code == COMPARISON_ANCHOR_ERROR
    write_json(tmp_path / COMPARISON_ANCHORS_PATH, _valid_document())
    anchors = load_comparison_anchors(tmp_path)
    colliding_ranked = [Route("pytorch-ranked", "Python", "PyTorch", "CPU", 4, "python_pytorch")]

    # When: disjointness against the ranked route roster is checked.
    with pytest.raises(BenchmarkError) as overlap:
        verify_anchors_disjoint_from_ranked_routes(anchors, colliding_ranked)

    # Then: an anchor cannot appear inside the ranked roster.
    assert overlap.value.code == COMPARISON_ANCHOR_ERROR


def _pytorch_execution(
    configuration_id: str = "pytorch_cpu_bf16",
    target_id: str = "cpu",
    compute_dtype: str = "bf16",
) -> JsonObject:
    return {
        "engine_id": "python_pytorch",
        "backend_id": "pytorch",
        "provider_id": "torch",
        "configuration_id": configuration_id,
        "target_id": target_id,
        "compute_dtype": compute_dtype,
    }


def _pytorch_report(
    configuration_id: str = "pytorch_cpu_bf16",
    target_id: str = "cpu",
    compute_dtype: str = "bf16",
) -> JsonObject:
    return {
        **COMPLETE,
        "requested_execution": _pytorch_execution(configuration_id, target_id, compute_dtype),
    }


def test_should_render_unranked_eager_pytorch_beside_ranked_routes_when_building_preview_page(
    tmp_path: Path,
) -> None:
    # Given: a preview repository carrying ranked Rust Burn and matching PyTorch anchor evidence.
    root = create_preview_repository(tmp_path)
    write_json(root / COMPARISON_ANCHORS_PATH, _valid_document())
    state = tmp_path / "state"
    record_jobs(
        state,
        [
            ("job-ranked", f"rust-burn-cpu-forward-session-{NETWORK_1}", "succeeded", COMPLETE),
            ("job-anchor-cpu", f"pytorch_cpu_bf16-{NETWORK_1}", "succeeded", _pytorch_report()),
        ],
    )

    # When: the preview page is built from the repository and retained queue.
    with closing(FileStore(state)) as store:
        page, ranked_route_count = build_preview_page(root, store)

    # Then: ranked count is unchanged, and eager PyTorch renders in a separate unranked table.
    assert ranked_route_count == 1
    assert "## Comparison anchors (unranked)" in page
    ranked_part, anchor_part = page.split("## Comparison anchors (unranked)", maxsplit=1)
    assert "| Rust Burn (eager) |" in ranked_part
    assert "| PyTorch (eager) |" not in ranked_part
    anchor_lines = [
        line for line in anchor_part.splitlines() if line.startswith("| PyTorch (eager) |")
    ]
    assert len(anchor_lines) == 1
    assert UNRANKED_ANCHOR_CAVEAT in anchor_lines[0]
    assert "| 2.61 |" in anchor_lines[0]


def test_should_refuse_preview_page_when_anchor_lookup_key_collides_with_ranked_plan_id(
    tmp_path: Path,
) -> None:
    # Given: anchor engine python_pytorch whose CPU BF16 configuration_id equals Rust Burn's plan.
    root = create_preview_repository(tmp_path)
    document = _valid_document()
    _configs_list(document)[1]["configuration_id"] = "rust-burn-cpu-forward-session"
    write_json(root / COMPARISON_ANCHORS_PATH, document)
    state = tmp_path / "state"
    record_jobs(
        state,
        [("job-ranked", f"rust-burn-cpu-forward-session-{NETWORK_1}", "succeeded", COMPLETE)],
    )

    # When: disjointness check and preview-page construction run with only a Rust Burn job present.
    anchors = load_comparison_anchors(root)
    ranked = registered_routes(root)
    with pytest.raises(BenchmarkError) as disjoint_refusal:
        verify_anchors_disjoint_from_ranked_routes(anchors, ranked)
    with closing(FileStore(state)) as store, pytest.raises(BenchmarkError) as page_refusal:
        build_preview_page(root, store)

    # Then: both refuse the colliding lookup key so Rust Burn timing never appears as PyTorch.
    assert disjoint_refusal.value.code == COMPARISON_ANCHOR_ERROR
    assert "rust-burn-cpu-forward-session" in str(disjoint_refusal.value)
    assert page_refusal.value.code == COMPARISON_ANCHOR_ERROR


@pytest.mark.parametrize(
    ("report", "binding_execution"),
    [
        pytest.param(COMPLETE, None, id="absent-requested-execution"),
        pytest.param(
            {
                **COMPLETE,
                "requested_execution": {**_pytorch_execution(), "engine_id": "rust_burn"},
            },
            None,
            id="mismatched-engine-id",
        ),
        pytest.param(
            {
                **COMPLETE,
                "requested_execution": {**_pytorch_execution(), "backend_id": "burn_flex"},
            },
            None,
            id="mismatched-backend-id",
        ),
        pytest.param(
            {
                **COMPLETE,
                "requested_execution": {**_pytorch_execution(), "provider_id": "burn"},
            },
            None,
            id="mismatched-provider-id",
        ),
        pytest.param(
            _pytorch_report(configuration_id="pytorch_cpu_fp32"),
            None,
            id="mismatched-configuration-id",
        ),
        pytest.param(
            _pytorch_report(target_id="rocm"),
            None,
            id="mismatched-target-id",
        ),
        pytest.param(
            _pytorch_report(compute_dtype="fp32"),
            None,
            id="mismatched-compute-dtype",
        ),
        pytest.param(
            {
                **COMPLETE,
                "requested_execution": {**_pytorch_execution(), "execution_mode": "compiled"},
            },
            None,
            id="mismatched-execution-mode",
        ),
        pytest.param(
            {**_pytorch_report(), "route_identity": {"engine_id": "rust_burn"}},
            None,
            id="mismatched-route-identity",
        ),
        pytest.param(
            _pytorch_report(),
            {**_pytorch_execution(), "engine_id": "rust_burn"},
            id="mismatched-retained-binding",
        ),
        pytest.param(
            _pytorch_report(),
            {**_pytorch_execution(), "execution_mode": "compiled"},
            id="mismatched-retained-binding-mode",
        ),
    ],
)
def test_should_refuse_anchor_timing_when_cell_execution_evidence_is_absent_or_mismatched(
    tmp_path: Path,
    report: JsonObject,
    binding_execution: JsonObject | None,
) -> None:
    # Given: a PyTorch anchor plan populated with absent or mismatched execution evidence.
    root = create_preview_repository(tmp_path)
    write_json(root / COMPARISON_ANCHORS_PATH, _valid_document())
    state = tmp_path / "state"
    record_jobs(
        state,
        [("job-anchor-bad", f"pytorch_cpu_bf16-{NETWORK_1}", "succeeded", report)],
    )
    if binding_execution is not None:
        result_dirs = list(
            (state / f"results/job-anchor-bad/pytorch_cpu_bf16-{NETWORK_1}").iterdir()
        )
        write_json(result_dirs[0] / "binding.json", {"requested_execution": binding_execution})

    # When: build_preview_page tries to attribute the populated anchor cell.
    with closing(FileStore(state)) as store, pytest.raises(BenchmarkError) as refusal:
        build_preview_page(root, store)

    # Then: absent or mismatched evidence fails closed instead of printing as PyTorch timing.
    assert refusal.value.code == COMPARISON_ANCHOR_ERROR


def test_should_label_eager_and_compiled_rows_when_both_modes_are_present(
    tmp_path: Path,
) -> None:
    # Given: a synthetic compiled route alongside the ordinary eager routes.
    root = create_preview_repository(tmp_path)
    document = _valid_document()
    _configs_list(document).append(
        {
            "configuration_id": "pytorch_cpu_bf16_compiled",
            "target_id": "cpu",
            "compute_dtype": "bf16",
            "execution_mode": "compiled",
        }
    )
    write_json(root / COMPARISON_ANCHORS_PATH, document)
    eager_report = {
        **COMPLETE,
        "requested_execution": {**_pytorch_execution(), "execution_mode": "eager"},
    }
    compiled_report = {
        **COMPLETE,
        "requested_execution": {
            **_pytorch_execution(configuration_id="pytorch_cpu_bf16_compiled"),
            "execution_mode": "compiled",
        },
    }
    state = tmp_path / "state"
    record_jobs(
        state,
        [
            ("job-eager", f"pytorch_cpu_bf16-{NETWORK_1}", "succeeded", eager_report),
            (
                "job-compiled",
                f"pytorch_cpu_bf16_compiled-{NETWORK_1}",
                "succeeded",
                compiled_report,
            ),
        ],
    )

    # When: side-by-side unranked routes and preview page are built and rendered.
    routes = comparison_anchor_routes(root, compute_dtype="bf16")
    rows = comparison_anchor_rows(routes)
    with closing(FileStore(state)) as store:
        page, ranked_count = build_preview_page(root, store)

    # Then: plain names stay unmarked while table rows render 'PyTorch (eager)' and '(compiled)'.
    assert ranked_count == 1
    assert [(row.name, row.table_name, row.execution_mode, row.ranked) for row in rows] == [
        ("PyTorch", "PyTorch (eager)", "eager", False),
        ("PyTorch", "PyTorch (compiled)", "compiled", False),
    ]
    _ranked_part, anchor_part = page.split("## Comparison anchors (unranked)", maxsplit=1)
    assert "| PyTorch (eager) |" in anchor_part
    assert "| PyTorch (compiled) |" in anchor_part
    assert anchor_part.count(UNRANKED_ANCHOR_CAVEAT) == len(rows)
    assert anchor_part.count("| 2.61 |") == len(rows)
