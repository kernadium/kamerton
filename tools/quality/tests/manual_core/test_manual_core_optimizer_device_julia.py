"""Julia source controls retain both registered and explicitly unregistered fixtures."""

import json
from dataclasses import replace
from pathlib import Path, PurePosixPath

import pytest
import rfc8785
from kamerton_quality.manual_core import manual_core, manual_core_mutations
from kamerton_quality.manual_core._manual_core_scopes import (
    OptimizerDeviceRole,
    ScopeRegistryError,
    SourceSelector,
    load_scope_registry,
)
from kamerton_quality.manual_core._manual_core_scopes_native import _arch_engine_id
from kamerton_quality.manual_core.manual_core_optimizer_device_julia import (
    optimizer_device_julia_findings,
)

_REPOSITORY = Path(__file__).resolve().parents[4]
_ROOT = Path("src/julia/Kamerton")
_OPENBLAS = _ROOT / "src/runner/training/cpu_blas_optimizer_executor.jl"
_HOST = _ROOT / "src/optimizer/state/optimizer_state.jl"
_PROGRAM = _ROOT / "src/compute/optimizer/compute_optimizer.jl"
_ADAPTER = _ROOT / "ext/runner/reactant_runner_training.jl"


def _role(*, bound: bool = True) -> OptimizerDeviceRole:
    decision = json.loads((_REPOSITORY / "spec/decisions/ARCH-001.json").read_bytes())
    rows = decision["normative_value"]["optimizer_device_ports"]["enforcement"][
        "consumer_path_roles"
    ]
    row = next(value for value in rows if _arch_engine_id(value) == "julia")

    def selector(name: str) -> SourceSelector:
        return SourceSelector(
            tuple(PurePosixPath(path) for path in row[name]["files"]),
            tuple(PurePosixPath(path) for path in row[name]["roots"]),
        )

    return OptimizerDeviceRole(
        "julia",
        "julia",
        selector("host_optimizer_selector"),
        selector("device_program_selector"),
        selector("adapter_selector"),
        tuple(row["device_permitted_compiler_namespaces"]),
        tuple(row["host_forbidden_namespaces"]),
        tuple(row["device_program_selector"]["files"]) if bound else (),
    )


@pytest.mark.parametrize("drift", (False, True), ids=("bound", "binding-drift"))
def test_should_bind_julia_roles_when_only_registered_source_contract_is_selected(
    tmp_path: Path, drift: bool
) -> None:
    # Given: the public scope registry, with or without its exact program bindings.
    manual_core_mutations._copy_policy(_REPOSITORY, tmp_path)
    path = tmp_path / "spec/manual-core-scopes.json"
    if drift:
        scope = json.loads(path.read_bytes())
        role = next(row for row in scope["optimizer_device_roles"] if row["engine_id"] == "julia")
        role["static_program_bindings"] = []
        path.write_bytes(rfc8785.dumps(scope))
    # When: the existing reader compares the scope with the protected source role.
    # Then: the real program, adapter and CPU host are bound; a partial binding refuses.
    if drift:
        with pytest.raises(ScopeRegistryError, match="exact registered Julia roles differ"):
            load_scope_registry(tmp_path)
    else:
        actual = [
            role
            for role in load_scope_registry(tmp_path).optimizer_device_roles
            if role.projection_id == "julia"
        ]
        assert actual == [_role()]
        assert actual[0].host_optimizer_selector.contains(PurePosixPath(_OPENBLAS))
        assert actual[0].adapter_selector.files == (PurePosixPath(_ADAPTER),)
        assert {path.name for path in actual[0].device_program_selector.files} == {
            "compute_optimizer.jl",
            "compute_q8_codec.jl",
            "compute_resident_optimizer.jl",
        }


@pytest.mark.parametrize(
    "fault",
    (
        "no-role",
        "duplicate-consumer",
        "wrong-pointer",
        "foreign-import",
        "empty-program",
        "empty-adapter",
        "missing-cpu-caller",
    ),
    ids=("role", "consumer", "pointer", "import", "program", "adapter", "cpu-caller"),
)
def test_should_refuse_unbound_registration_when_julia_authority_is_incomplete(
    tmp_path: Path, fault: str
) -> None:
    # Given: an otherwise valid registered consumer and a single damaged authority entry.
    manual_core_mutations._copy_policy(_REPOSITORY, tmp_path)
    path = tmp_path / "spec/decisions/ARCH-001.json"
    document = json.loads(path.read_bytes())
    ports = document["normative_value"]["optimizer_device_ports"]
    rows = ports["enforcement"]["consumer_path_roles"]
    role = next(row for row in rows if row["engine_id"] == "julia")
    consumer = next(row for row in ports["consumers"] if row["engine_id"] == "julia")
    if fault == "no-role":
        rows.remove(role)
    elif fault == "duplicate-consumer":
        ports["consumers"].append(consumer)
    elif fault == "wrong-pointer":
        consumer["source_selector_pointer"] += "/0"
    elif fault == "foreign-import":
        consumer["compiler_language_imports"] = ["ForeignRuntime"]
    elif fault == "missing-cpu-caller":
        role["host_optimizer_selector"]["files"].remove(_OPENBLAS.as_posix())
    else:
        selector = "adapter_selector" if fault == "empty-adapter" else "device_program_selector"
        role[selector]["files"] = []
    path.write_bytes(rfc8785.dumps(document))
    # When: load the damaged role.
    # Then: it fails in the authority binding, not by coincidence later.
    with pytest.raises(ScopeRegistryError, match=r"MCORE_SCOPE_BINDING.*Julia optimizer"):
        load_scope_registry(tmp_path)


@pytest.mark.parametrize(
    "missing", (_OPENBLAS, _PROGRAM, _ADAPTER), ids=("host-caller", "program", "adapter")
)
def test_should_flag_the_missing_source_when_a_registered_file_is_absent(
    tmp_path: Path, missing: Path
) -> None:
    # Given: a registered, otherwise complete source inventory with one file missing.
    manual_core_mutations._copy_policy(_REPOSITORY, tmp_path)
    (tmp_path / missing).unlink()
    # When: the normal complete-tree gate runs.
    result = manual_core.check_manual_core(tmp_path)
    # Then: it names exactly the missing source.
    assert [(item.rule_id, item.subject) for item in result.findings] == [
        ("MCORE_OPTIMIZER_DEVICE_SCOPE", missing.as_posix())
    ]


def _write(root: Path, logical: Path, source: str) -> Path:
    path = root / logical
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("path", "source", "expected"),
    (
        (_HOST, "import Reactant as Runtime\nRuntime.to_rarray([0])\n", "HOST_IMPORT"),
        (_OPENBLAS, "export Reactant\n", "HOST_IMPORT"),
        (_HOST, 'value = "$(Reactant.forbidden())"\n', "HOST_IMPORT"),
        (_PROGRAM, "import Reactant as Runtime\nRuntime.to_rarray\n", "SCOPE"),
        (_PROGRAM, "using Optimisers: AdamW\nAdamW\n", "POLICY_LEAK"),
        (_ADAPTER, "using Flux: Optimise\nOptimise\n", "POLICY_LEAK"),
        (_PROGRAM, 'include("../../../ext/runner/reactant_runner_training.jl")\n', "PROGRAM_CYCLE"),
        (
            _PROGRAM,
            "KamertonReactantExt.reactant_optimizer_adapter.execute()\n",
            "PROGRAM_CYCLE",
        ),
        (_PROGRAM, "include(PROGRAM_PATH)\n", "SCOPE"),
        (_ROOT / "other/borrowed_optimizer_adapter.jl", "nothing\n", "SCOPE"),
    ),
    ids=(
        "host-runtime",
        "host-export",
        "interpolated-runtime",
        "program-runtime",
        "program-policy",
        "adapter-policy",
        "adapter-include",
        "qualified-adapter",
        "dynamic-include",
        "foreign-adapter",
    ),
)
def test_should_reject_boundary_crossing_when_julia_source_escapes_its_role(
    tmp_path: Path, path: Path, source: str, expected: str
) -> None:
    # Given: one source payload crossing its exact fixture role boundary.
    source_path = _write(tmp_path, path, source)
    # When: the existing Julia owner reader examines the payload.
    findings = optimizer_device_julia_findings(tmp_path, (source_path,), (_role(),))
    # Then: the named boundary rule fires without an ambient compiler exception.
    assert {finding.rule_id for finding in findings} == {f"MCORE_OPTIMIZER_DEVICE_{expected}"}


@pytest.mark.parametrize(
    ("path", "source"),
    (
        (_ROOT / "src/optimizer.jl", 'include("optimizer/optimizer_types.jl")\n'),
        (_HOST, '#= outer #= Reactant.to_rarray =# =#\nlabel(role) = "$role"\n'),
        (_PROGRAM, "using Reactant: TracedRNumber\nconst NUMBER = TracedRNumber\n"),
        (_ADAPTER, "using Reactant\nallocate() = Reactant.to_rarray(Float32[0])\n"),
    ),
    ids=("host-static-include", "masked-source", "compiler-primitive", "adapter-allocation"),
)
def test_should_accept_permissions_when_source_stays_inside_the_exact_fixture_role(
    tmp_path: Path, path: Path, source: str
) -> None:
    # Given: a payload using only the fixture's role-specific permissions.
    source_path = _write(tmp_path, path, source)
    # When: the existing Julia reader checks the role and namespace boundaries.
    # Then: no boundary finding is introduced.
    assert optimizer_device_julia_findings(tmp_path, (source_path,), (_role(),)) == ()


def test_should_require_static_binding_when_the_registered_role_is_selected(tmp_path: Path) -> None:
    # Given: compiler-bearing source and absent or incomplete fixture bindings.
    source = _write(
        tmp_path, _PROGRAM, "using Reactant: TracedRNumber\nconst NUMBER = TracedRNumber\n"
    )
    # When: the reader checks each supplied binding and the actual registered denominator.
    # Then: incomplete bindings refuse and actual Julia roles agree with registration.
    for roles in ((), (_role(bound=False),)):
        findings = optimizer_device_julia_findings(tmp_path, (source,), roles)
        assert {finding.rule_id for finding in findings} == {"MCORE_OPTIMIZER_DEVICE_SCOPE"}
    registered = {
        row["engine_id"]
        for row in json.loads((_REPOSITORY / "spec/engines.json").read_bytes())["engines"]
    }
    actual = load_scope_registry(_REPOSITORY).optimizer_device_roles
    assert "julia" in registered
    assert [role.engine_id for role in actual if role.projection_id == "julia"] == ["julia"]


@pytest.mark.parametrize(
    "mutation",
    sorted(
        value
        for value in manual_core_mutations.MUTATION_IDS
        if value.startswith("MCORE_OPTIMIZER_DEVICE_")
    ),
    ids=("host-import", "policy-leak", "program-cycle", "scope"),
)
def test_should_fire_existing_gate_dispatch_when_a_fixture_role_is_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    # Given: only this process receives a prospective role; installed authority is unchanged.
    registry = replace(
        load_scope_registry(_REPOSITORY),
        optimizer_device_roles=(_role(),),
    )
    monkeypatch.setattr(manual_core, "load_scope_registry", lambda _: registry)
    monkeypatch.setattr(manual_core_mutations, "load_scope_registry", lambda _: registry)
    fixture = tmp_path / "mutation"
    fixture.mkdir()
    # When: the existing complete mutation entry scans the isolated role fixture.
    # Then: the exact registered mutation identity fires.
    assert manual_core_mutations.run_mutation(_REPOSITORY, mutation, fixture) == mutation


def test_should_scan_julia_source_when_the_current_fixture_has_no_registration(
    tmp_path: Path,
) -> None:
    # Given: optimizer sources remain in the checkout but no Julia engine is registered.
    manual_core_mutations._copy_policy(_REPOSITORY, tmp_path)
    spec = tmp_path / "spec"
    engines = json.loads((spec / "engines.json").read_bytes())
    engines["engines"] = [row for row in engines["engines"] if row["engine_id"] != "julia"]
    (spec / "engines.json").write_bytes(rfc8785.dumps(engines))
    scope = json.loads((spec / "manual-core-scopes.json").read_bytes())
    scope["optimizer_device_roles"] = [
        row for row in scope["optimizer_device_roles"] if row["engine_id"] != "julia"
    ]
    (spec / "manual-core-scopes.json").write_bytes(rfc8785.dumps(scope))
    _write(tmp_path, _PROGRAM, "nothing\n")
    # When: the existing complete gate examines that source tree.
    result = manual_core.check_manual_core(tmp_path)
    # Then: the actual program and its adapter are both refused by name.
    assert {finding.rule_id for finding in result.findings} == {"MCORE_OPTIMIZER_DEVICE_SCOPE"}
    reported_paths = {finding.subject for finding in result.findings}
    assert {_PROGRAM.as_posix(), _ADAPTER.as_posix()} <= reported_paths


@pytest.mark.parametrize(
    ("source_path", "included_kind", "expected"),
    (
        pytest.param(_PROGRAM, "device_program", None, id="same-program-role"),
        pytest.param(_ADAPTER, "adapter", None, id="same-adapter-role"),
        pytest.param(_PROGRAM, "adapter", "SCOPE", id="program-to-adapter-role"),
        pytest.param(_ADAPTER, "device_program", "SCOPE", id="adapter-to-program-role"),
        pytest.param(_PROGRAM, None, "SCOPE", id="unassigned-program-include"),
        pytest.param(_ADAPTER, None, "SCOPE", id="unassigned-adapter-include"),
    ),
)
def test_should_preserve_source_role_when_a_finite_helper_is_included(
    tmp_path: Path, source_path: Path, included_kind: str | None, expected: str | None
) -> None:
    # Given: one caller role and a helper assigned explicitly or not assigned at all.
    helper = source_path.parent / "finite_helper.jl"
    role = _role()
    if included_kind is not None:
        field = f"{included_kind}_selector"
        selector = getattr(role, field)
        role = replace(
            role, **{field: replace(selector, files=(*selector.files, PurePosixPath(helper)))}
        )
    path = _write(tmp_path, source_path, 'include("finite_helper.jl")\n')
    # When: the existing scanner authenticates the caller's complete static include.
    findings = optimizer_device_julia_findings(tmp_path, (path,), (role,))
    # Then: same-role composition succeeds; missing and cross-role composition refuse.
    assert {finding.rule_id for finding in findings} == (
        set() if expected is None else {f"MCORE_OPTIMIZER_DEVICE_{expected}"}
    )


@pytest.mark.parametrize(
    ("include_path", "helper_kind", "expected"),
    (
        pytest.param("../helpers/finite_helper.jl", "host_optimizer", None, id="sibling-host"),
        pytest.param(
            "../state/../helpers/finite_helper.jl",
            "host_optimizer",
            None,
            id="repeated-parent-host",
        ),
        pytest.param("../helpers/unknown.jl", None, "HOST_IMPORT", id="unknown-sibling"),
        pytest.param(
            "../../../../../foreign/finite_helper.jl",
            None,
            "HOST_IMPORT",
            id="outside-source-root",
        ),
        pytest.param(
            "../../../../../../../../finite_helper.jl",
            None,
            "HOST_IMPORT",
            id="outside-repository-root",
        ),
        pytest.param(
            "../state/../../../../foreign/finite_helper.jl",
            None,
            "HOST_IMPORT",
            id="prefix-escape",
        ),
        pytest.param(
            "../helpers/finite_helper.jl", "device_program", "HOST_IMPORT", id="host-to-program"
        ),
        pytest.param("../helpers/finite_helper.jl", "adapter", "HOST_IMPORT", id="host-to-adapter"),
    ),
)
def test_should_authenticate_lexical_target_when_an_include_crosses_concern_folders(
    tmp_path: Path, include_path: str, helper_kind: str | None, expected: str | None
) -> None:
    # Given: an exact host source and a sibling helper with explicit, closed role ownership.
    source = _ROOT / "src/optimizer/state/include_fixture.jl"
    helper = _ROOT / "src/optimizer/helpers/finite_helper.jl"
    role = _role()
    role = replace(
        role,
        host_optimizer_selector=SourceSelector((PurePosixPath(source),), ()),
    )
    if helper_kind is not None:
        field = f"{helper_kind}_selector"
        selector = getattr(role, field)
        role = replace(
            role, **{field: replace(selector, files=(*selector.files, PurePosixPath(helper)))}
        )
    _write(tmp_path, helper, "nothing\n")
    path = _write(tmp_path, source, f'include("{include_path}")\n')
    # When: the reader resolves the lexical include without following the live filesystem.
    findings = optimizer_device_julia_findings(tmp_path, (path,), (role,))
    # Then: only the declared same-role sibling is accepted; escapes and role changes refuse.
    assert {finding.rule_id for finding in findings} == (
        set() if expected is None else {f"MCORE_OPTIMIZER_DEVICE_{expected}"}
    )
