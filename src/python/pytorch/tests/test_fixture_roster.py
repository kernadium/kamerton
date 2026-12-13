import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.protocol_records import (
    expand_authenticated_selftest_inventory,
)
from kamerton_python_shared.selftest.case_sources import SELFTEST_INVENTORY_PATH
from kamerton_python_shared.selftest.declared_roster import declared_fixture_roster

from kamerton_pytorch.package_build import SOURCE_ROOTS, build_fixture_roster, source_checkout
from kamerton_pytorch.routes import EAGER_ROUTES


def test_should_bind_both_fixtures_when_expanding_eager_routes_without_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the actual benchmark roster and build inventory, and an impostor in the caller's cwd.
    root = source_checkout()
    inventory = json.loads((root / SELFTEST_INVENTORY_PATH).read_bytes())
    anchors = json.loads((root / "benchmarks/comparison-anchors.json").read_bytes())["anchors"]
    anchor = next(item for item in anchors if item["engine_id"] == "python_pytorch")
    admitted = {
        (item["configuration_id"], item["target_id"], item["compute_dtype"])
        for item in anchor["configurations"]
        if item["execution_mode"] == "eager"
    }
    impostor = tmp_path / SELFTEST_INVENTORY_PATH
    impostor.parent.mkdir(parents=True)
    impostor.write_bytes(b"not a fixture inventory")
    monkeypatch.chdir(tmp_path)
    # When: declaration expands the retained inputs; no device or selftest is invoked here.
    payload = build_fixture_roster()
    rows = json.loads(payload)
    # Then: common answers are unchanged, and the real templates and route identities join.
    assert rfc8785.dumps(rows) == payload
    assert [row["fixture_id"] for row in rows] == sorted({row["fixture_id"] for row in rows})
    assert [row for row in rows if "__" not in row["fixture_id"]] == inventory["common_rows"]
    templates = {
        (item["row"]["fixture_id"], item["numeric_mode"]): item["row"]
        for item in inventory["route_templates"]
    }
    observed: Counter[tuple[str, str, str]] = Counter()
    for row in rows:
        template, separator, digest = row["fixture_id"].partition("__")
        if not separator:
            continue
        execution = row["comparison"]["admitted_route"]
        assert execution["engine_id"] == anchor["engine_id"]
        assert (execution["backend_id"], execution["provider_id"]) == (
            anchor["backend_id"],
            anchor["provider_id"],
        )
        assert digest == hashlib.sha256(rfc8785.dumps(execution)).hexdigest()
        submitted = templates[template, execution["compute_dtype"]]
        assert row["input_sha256"] == submitted["input_sha256"]
        assert row["comparison"] == {**submitted["comparison"], "admitted_route": execution}
        observed[
            execution["configuration_id"], execution["target_id"], execution["compute_dtype"]
        ] += 1
    fixtures_per_route = 2
    assert admitted and observed == dict.fromkeys(admitted, fixtures_per_route)


def test_should_refuse_fixture_roster_when_routes_mix_two_engines() -> None:
    # Given: two complete executions that disagree about whose fixtures they declare.
    first = EAGER_ROUTES[0]
    routes = (first, replace(first, engine_id="other"))
    # When: checking ownership, before even interpreting the caller's bytes.
    # Then: their data cannot be combined into one apparently valid capability digest.
    with pytest.raises(ValueError, match="routes of one engine"):
        declared_fixture_roster(
            source_checkout(),
            SOURCE_ROOTS,
            b"",
            routes,
            expand=expand_authenticated_selftest_inventory,
        )
