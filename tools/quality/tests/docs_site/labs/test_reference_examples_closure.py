"""Static and runtime canonical source-closure tests for docs-site educational examples."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from kamerton_canonical.configuration.codec import canonical_bytes
from kamerton_canonical.configuration.source_closure import (
    canonical_source_closure,
    imported_canonical_modules,
)

_ROOT = Path(__file__).resolve().parents[5]
_CANONICAL = _ROOT / "canonical-reference/src/kamerton_canonical"
_DOCS_DIR = _ROOT / "tools/quality/src/kamerton_quality/docs_site"
_DOCS_PRODUCERS = (_DOCS_DIR / "reference_examples.py", _DOCS_DIR / "muon_examples.py")


def _docs_closure_digest(package_root: Path) -> str:
    entries = imported_canonical_modules(package_root, _DOCS_PRODUCERS)
    rows = [
        [
            path.relative_to(package_root).as_posix(),
            hashlib.sha256(path.read_bytes()).hexdigest(),
        ]
        for path in canonical_source_closure(package_root, entries)
    ]
    return hashlib.sha256(canonical_bytes(rows)).hexdigest()


def test_should_scope_docs_examples_closure_when_excluding_diagnostics_and_calibration() -> None:
    # Given: the docs-site educational-examples producer modules.
    entries = imported_canonical_modules(_CANONICAL, _DOCS_PRODUCERS)

    # When: static transitive closure resolves every reachable canonical source file.
    included = {
        path.relative_to(_CANONICAL).as_posix()
        for path in canonical_source_closure(_CANONICAL, entries)
    }

    # Then: real numerical owners stay included and diagnostics/calibration stay excluded.
    assert "engine/inference.py" in included
    assert "kernels/operators.py" in included
    assert "optimizer/muon/newton_schulz.py" in included
    assert not any(name.startswith("diagnostics/") for name in included)


def test_should_change_docs_closure_digest_only_for_producer_edits_when_mutated(
    tmp_path: Path,
) -> None:
    # Given: an isolated copy of kamerton_canonical hashed through the docs-site producer entries.
    copied = tmp_path / "kamerton_canonical"
    shutil.copytree(_CANONICAL, copied, ignore=shutil.ignore_patterns("__pycache__"))
    baseline = _docs_closure_digest(copied)

    # When: offline calibration/tolerance modules are mutated, then forward and Muon kernels change.
    for relative in (
        "diagnostics/gradient_row_evidence.py",
        "diagnostics/tolerance_calibration.py",
        "diagnostics/tolerance.py",
        "runner/tolerance_evidence/tolerance_calibration_controls.py",
    ):
        target = copied / relative
        target.write_text(target.read_text(encoding="utf-8") + "\n# marker\n", encoding="utf-8")
    after_non_producer = _docs_closure_digest(copied)
    operators = copied / "kernels/operators.py"
    operators.write_text(operators.read_text(encoding="utf-8") + "\n# marker\n", encoding="utf-8")
    after_forward_kernel = _docs_closure_digest(copied)
    muon_kernel = copied / "optimizer/muon/newton_schulz.py"
    muon_kernel.write_text(
        muon_kernel.read_text(encoding="utf-8") + "\n# marker\n", encoding="utf-8"
    )
    after_muon_kernel = _docs_closure_digest(copied)

    # Then: non-producer edits leave the digest unchanged while kernel edits invalidate it.
    assert after_non_producer == baseline
    assert after_forward_kernel != baseline
    assert after_muon_kernel != after_forward_kernel


def test_should_cover_every_runtime_imported_module_when_docs_examples_producer_executes() -> None:
    # Given: a fresh subprocess executing the real docs-site educational-examples generator.
    probe = (
        "import sys; from pathlib import Path; "
        "from kamerton_canonical.configuration.source_closure import ("
        "canonical_source_closure, imported_canonical_modules); "
        "from kamerton_quality.docs_site import reference_examples; "
        "pkg = Path(sys.argv[1]).resolve(); "
        "root = Path(sys.argv[2]).resolve(); "
        "reference_examples.examples(root); "
        "ddir = root / 'tools/quality/src/kamerton_quality/docs_site'; "
        "entries = imported_canonical_modules(pkg, ("
        "ddir / 'reference_examples.py', ddir / 'muon_examples.py')); "
        "closure = {p.resolve() for p in canonical_source_closure(pkg, entries)}; "
        "runtime = {Path(m.__file__).resolve() for n, m in sys.modules.items() "
        "if (n == 'kamerton_canonical' or n.startswith('kamerton_canonical.')) "
        "and getattr(m, '__file__', None)}; "
        "missing = sorted(p.relative_to(pkg).as_posix() for p in runtime - closure); "
        "assert not missing, missing"
    )
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    search_paths = [
        _ROOT / "canonical-reference/src",
        _ROOT / "canonical-reference",
        _ROOT / "tools/test-harness/src",
        _ROOT / "tools/quality/src",
    ]
    if existing := env.get("PYTHONPATH"):
        search_paths.append(Path(existing))
    env["PYTHONPATH"] = os.pathsep.join(str(path) for path in search_paths)

    # When: reference_examples.examples() runs and loaded kamerton_canonical modules are inspected.
    result = subprocess.run(
        [sys.executable, "-B", "-c", probe, str(_CANONICAL), str(_ROOT)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=60,
    )

    # Then: every runtime-imported kamerton_canonical module is inside the hashed closure.
    assert result.returncode == 0, result.stderr
