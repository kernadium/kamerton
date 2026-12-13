"""Static producer source-closure tests for reference answers and Muon KATs."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from kamerton_canonical.configuration.codec import canonical_bytes
from kamerton_canonical.configuration.errors import ConfigurationError
from kamerton_canonical.configuration.source_closure import (
    canonical_source_closure,
    imported_canonical_modules,
)

_ROOT = Path(__file__).resolve().parents[3]
_CANONICAL = _ROOT / "canonical-reference/src/kamerton_canonical"
_NON_PRODUCER_DIAGNOSTICS = {
    "diagnostics/gradient_row_evidence.py",
    "diagnostics/tolerance_calibration.py",
    "diagnostics/tolerance_calibration_store.py",
    "diagnostics/tolerance_elementwise.py",
    "diagnostics/tolerance_numeric.py",
    "runner/tolerance_evidence/tolerance_calibration_controls.py",
}


def _relative_set(paths: tuple[Path, ...]) -> set[str]:
    return {path.relative_to(_CANONICAL).as_posix() for path in paths}


def _forward_entries(package_root: Path) -> tuple[str, ...]:
    forward_dir = _ROOT / "tools/test-harness/src/kamerton_benchmark/forward_session"
    return (
        *imported_canonical_modules(
            package_root,
            (
                forward_dir / "reference" / "source.py",
                forward_dir / "reference_answer.py",
                forward_dir / "reference_examples.py",
            ),
        ),
        "kamerton_canonical.runner.suite.suite_authority",
    )


def _assert_runtime_closure(probe: str, extra_paths: tuple[Path, ...] = ()) -> None:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    search_paths = [_ROOT / "canonical-reference/src", _ROOT / "canonical-reference", *extra_paths]
    existing = env.get("PYTHONPATH")
    if existing:
        search_paths.append(Path(existing))
    env["PYTHONPATH"] = os.pathsep.join(str(path) for path in search_paths)
    result = subprocess.run(
        [sys.executable, "-B", "-c", probe, str(_CANONICAL), str(_ROOT)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_should_scope_forward_answer_closure_when_excluding_calibration_and_row_judges() -> None:
    # Given: forward-answer producer modules imported by reference_answer and reference_examples.
    entries = _forward_entries(_CANONICAL)
    # When: static transitive closure resolves every reachable canonical source file.
    included = _relative_set(canonical_source_closure(_CANONICAL, entries))
    # Then: forward/tolerance-asset producers are included while calibration/row judges are absent.
    assert "engine/inference.py" in included
    assert "kernels/operators.py" in included
    assert "data_type/bfloat16.py" in included
    assert "runner/tolerance_evidence/tolerance_asset.py" in included
    assert included.isdisjoint(_NON_PRODUCER_DIAGNOSTICS)


def test_should_scope_muon_kat_closure_when_excluding_diagnostics_and_calibration() -> None:
    # Given: the Muon KAT producer module.
    muon_included = _relative_set(
        canonical_source_closure(
            _CANONICAL, ("kamerton_canonical.runner.muon_reference_assets.vectors",)
        )
    )
    # When: the closure is compared against numerical producers and diagnostics modules.
    # Then: the closure retains its real numerical owners and omits all diagnostics/calibration.
    assert "optimizer/update/core.py" in muon_included
    assert "optimizer/muon/newton_schulz.py" in muon_included
    assert not any(name.startswith("diagnostics/") for name in muon_included)


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        pytest.param((), "at least one entry module", id="empty-entries"),
        pytest.param(("kamerton_canonical.does_not_exist",), "not found", id="missing-module"),
    ],
)
def test_should_refuse_invalid_closure_inputs_when_entries_are_empty_or_absent(
    entries: tuple[str, ...], message: str
) -> None:
    # Given: invalid entry-module declarations.
    # When: closure discovery resolves those invalid entries.
    # Then: it fails closed instead of silently returning an empty hash.
    with pytest.raises(ConfigurationError, match=message):
        canonical_source_closure(_CANONICAL, entries)


def test_should_refuse_closure_when_package_root_is_file_or_relative_import_escapes(
    tmp_path: Path,
) -> None:
    # Given: a regular file passed as package root and a synthetic module escaping the package.
    not_a_dir = tmp_path / "not_a_dir.py"
    not_a_dir.write_text("x = 1\n", encoding="utf-8")
    fake_pkg = tmp_path / "fake_pkg"
    fake_pkg.mkdir()
    (fake_pkg / "bad_rel.py").write_text("from ....escaped import value\n", encoding="utf-8")
    # When: canonical_source_closure validates the root and parses the malformed relative import.
    # Then: both invalid conditions raise ConfigurationError instead of silently skipping files.
    with pytest.raises(ConfigurationError, match="not a directory"):
        canonical_source_closure(not_a_dir, ("kamerton_canonical.configuration",))
    with pytest.raises(ConfigurationError, match="invalid relative import"):
        canonical_source_closure(fake_pkg, ("kamerton_canonical.bad_rel",))


def test_should_refuse_imported_modules_when_source_has_no_canonical_imports_or_is_symlink(
    tmp_path: Path,
) -> None:
    # Given: a plain file without canonical imports and a symlinked Python file.
    plain = tmp_path / "plain.py"
    plain.write_text("import math\n", encoding="utf-8")
    alias = tmp_path / "alias.py"
    alias.symlink_to(plain)
    # When: imported_canonical_modules inspects both invalid paths.
    # Then: both invalid inputs fail closed with ConfigurationError.
    with pytest.raises(ConfigurationError, match="no kamerton_canonical"):
        imported_canonical_modules(_CANONICAL, (plain,))
    with pytest.raises(ConfigurationError, match="regular file"):
        imported_canonical_modules(_CANONICAL, (alias,))
    with pytest.raises(ConfigurationError, match="at least one source file"):
        imported_canonical_modules(_CANONICAL, ())


def test_should_traverse_namespace_subdir_when_init_is_absent_and_relative_is_empty(
    tmp_path: Path,
) -> None:
    # Given: a package whose nested folder omits __init__.py and uses a root relative import.
    pkg = tmp_path / "kamerton_canonical"
    (pkg / "ns").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "ns" / "leaf.py").write_text("from ... import nothing\n", encoding="utf-8")
    # When: static source closure traverses the leaf inside the namespace folder.
    included = canonical_source_closure(pkg, ("kamerton_canonical.ns.leaf",))
    # Then: the root __init__.py and leaf are retained without failing on the empty parent module.
    assert [path.relative_to(pkg).as_posix() for path in included] == ["__init__.py", "ns/leaf.py"]


def _closure_digest(package_root: Path, entries: tuple[str, ...]) -> str:
    rows = [
        [
            path.relative_to(package_root).as_posix(),
            hashlib.sha256(path.read_bytes()).hexdigest(),
        ]
        for path in canonical_source_closure(package_root, entries)
    ]
    return hashlib.sha256(canonical_bytes(rows)).hexdigest()


def test_should_change_digest_only_for_producer_edits_when_planted_mutations_are_applied(
    tmp_path: Path,
) -> None:
    # Given: an isolated copy of kamerton_canonical and the forward and Muon producer entry sets.
    copied = tmp_path / "kamerton_canonical"
    shutil.copytree(_CANONICAL, copied, ignore=shutil.ignore_patterns("__pycache__"))
    forward_entries = _forward_entries(copied)
    muon_entries = ("kamerton_canonical.runner.muon_reference_assets.vectors",)
    before = {
        "forward": _closure_digest(copied, forward_entries),
        "muon": _closure_digest(copied, muon_entries),
    }
    # When: calibration/row-evidence modules are mutated, then forward and Muon kernels are mutated.
    for relative in (
        "diagnostics/gradient_row_evidence.py",
        "diagnostics/tolerance_calibration.py",
        "runner/tolerance_evidence/tolerance_calibration_controls.py",
    ):
        target = copied / relative
        target.write_text(target.read_text(encoding="utf-8") + "\n# marker\n", encoding="utf-8")
    after_diag = {
        "forward": _closure_digest(copied, forward_entries),
        "muon": _closure_digest(copied, muon_entries),
    }
    tolerance = copied / "diagnostics/tolerance.py"
    tolerance.write_text(tolerance.read_text(encoding="utf-8") + "\n# marker\n", encoding="utf-8")
    after_tolerance = {
        "forward": _closure_digest(copied, forward_entries),
        "muon": _closure_digest(copied, muon_entries),
    }
    operators = copied / "kernels/operators.py"
    operators.write_text(operators.read_text(encoding="utf-8") + "\n# marker\n", encoding="utf-8")
    after_kernel = _closure_digest(copied, forward_entries)
    muon_kernel = copied / "optimizer/muon/newton_schulz.py"
    muon_kernel.write_text(
        muon_kernel.read_text(encoding="utf-8") + "\n# marker\n", encoding="utf-8"
    )
    after_muon = _closure_digest(copied, muon_entries)
    # Then: calibration/row-evidence edits leave both digests unchanged; tolerance-asset edits
    # invalidate only forward; forward-kernel and Muon-kernel edits invalidate their producers.
    assert after_diag == before
    assert after_tolerance["forward"] != before["forward"]
    assert after_tolerance["muon"] == before["muon"]
    assert after_kernel != after_tolerance["forward"]
    assert after_muon != before["muon"]


def test_should_cover_every_runtime_imported_module_when_muon_producer_executes() -> None:
    # Given: a fresh subprocess executing the real Muon KAT generator.
    probe = (
        "import sys; from pathlib import Path; "
        "from kamerton_canonical.configuration.source_closure import canonical_source_closure; "
        "from kamerton_canonical.runner.muon_reference_assets.vectors import generate_vectors; "
        "generate_vectors(); "
        "pkg = Path(sys.argv[1]).resolve(); "
        "closure = {p.resolve() for p in canonical_source_closure("
        "pkg, ('kamerton_canonical.runner.muon_reference_assets.vectors',))}; "
        "runtime = {Path(m.__file__).resolve() for n, m in sys.modules.items() "
        "if (n == 'kamerton_canonical' or n.startswith('kamerton_canonical.')) "
        "and getattr(m, '__file__', None)}; "
        "missing = sorted(p.relative_to(pkg).as_posix() for p in runtime - closure); "
        "assert not missing, missing"
    )
    # When: the real producer runs and its loaded kamerton_canonical modules are inspected.
    # Then: every runtime-imported kamerton_canonical module is inside the hashed closure.
    _assert_runtime_closure(probe)


def test_should_cover_every_runtime_imported_module_when_forward_answer_producer_executes() -> None:
    # Given: a fresh subprocess executing the real forward-answer producer path on a tiny model.
    probe = (
        "import sys; from pathlib import Path; import numpy as np; "
        "from kamerton_benchmark.forward_session import reference_answer, reference_examples; "
        "from kamerton_canonical.configuration import ("
        "ModelConfiguration, WorkloadConfiguration, decode_initialization_input, "
        "initialization_input_bytes, initialization_input_sha256, model_sha256); "
        "from kamerton_canonical.configuration.source_closure import ("
        "canonical_source_closure, imported_canonical_modules); "
        "from kamerton_canonical.diagnostics.tolerance_asset_codec import encode_tolerance_asset; "
        "from kamerton_canonical.engine import ("
        "ForwardEvaluationRequest, ForwardNumericRequest, evaluate_forward, "
        "initialize_parameters); "
        "from kamerton_canonical.runner.suite import suite_authority; "
        "from kamerton_canonical.runner.tolerance_evidence.tolerance_asset import "
        "derive_graph_phase_tolerance_asset; "
        "model = ModelConfiguration(input_width=2, model_width=2, intermediate_width=2, "
        "block_count=1, output_width=2, output_bias=False, rms_epsilon=1e-6); "
        "batch = WorkloadConfiguration(batch_size=1, loss_identity=None); "
        "init_bytes = initialization_input_bytes(1); "
        "params = initialize_parameters(model, decode_initialization_input("
        "init_bytes, expected_byte_count=len(init_bytes), "
        "expected_sha256=initialization_input_sha256(init_bytes))); "
        "x = np.asarray([[0.25, -0.5]], dtype=np.float32); "
        "ev = evaluate_forward(model, batch, params, x, "
        "ForwardEvaluationRequest('reference_answer', model_sha256(model), "
        "ForwardNumericRequest('bf16', True), False)); "
        "assert ev.numeric_trace is not None; "
        "encode_tolerance_asset(derive_graph_phase_tolerance_asset("
        "model, batch, 'canonical_forward_v1', 'bf16', ev.numeric_trace)); "
        "reference_answer.stored_output(ev.output, 'bf16'); "
        "_ = (reference_examples, suite_authority.CANONICAL_NUMERICS_ID); "
        "pkg = Path(sys.argv[1]).resolve(); "
        "root = Path(sys.argv[2]).resolve(); "
        "fdir = root / 'tools/test-harness/src/kamerton_benchmark/forward_session'; "
        "entries = (*imported_canonical_modules(pkg, ("
        "fdir / 'reference' / 'source.py', fdir / 'reference_answer.py', "
        "fdir / 'reference_examples.py')), "
        "'kamerton_canonical.runner.suite.suite_authority'); "
        "closure = {p.resolve() for p in canonical_source_closure(pkg, entries)}; "
        "runtime = {Path(m.__file__).resolve() for n, m in sys.modules.items() "
        "if (n == 'kamerton_canonical' or n.startswith('kamerton_canonical.')) "
        "and getattr(m, '__file__', None)}; "
        "missing = sorted(p.relative_to(pkg).as_posix() for p in runtime - closure); "
        "assert not missing, missing"
    )
    # When: the forward-answer path runs and its loaded kamerton_canonical modules are inspected.
    # Then: every runtime-imported kamerton_canonical module is inside the hashed closure.
    _assert_runtime_closure(probe, (_ROOT / "tools/test-harness/src",))
