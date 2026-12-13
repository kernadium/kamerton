"""Selected Python-layout metadata ownership and adjacent explicit mutation controls."""

import json
from copy import deepcopy
from pathlib import Path

from kamerton_quality.architecture_edges.architecture_edges_model import (
    EdgeFinding,
    evaluate_edge,
    load_dependency_matrix,
)
from kamerton_quality.architecture_edges.architecture_edges_units import (
    LayoutInput,
    audit_python_layout,
)

_ROOT = Path(__file__).resolve().parents[4]
_LAYOUT = "spec/python-package-layout.json"


def _findings(document: dict[str, object]) -> tuple[EdgeFinding, ...]:
    decision = json.loads((_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    matrix = load_dependency_matrix(decision)
    layout = LayoutInput(
        _ROOT,
        document,
        _LAYOUT,
        frozenset({"python_jax", "python_triton", "python_iree"}),
        decision,
        matrix,
    )
    findings: list[EdgeFinding] = []
    for audit in audit_python_layout(layout):
        findings.extend(audit.findings)
        findings.extend(
            hit
            for edge in audit.edges
            if (hit := evaluate_edge(matrix, audit.context, edge)) is not None
        )
    return tuple(findings)


class WhenTheSelectedPythonSemanticLayoutIsAudited:
    def should_admit_the_exact_metadata_symbols_without_changing_the_installed_layout(
        self,
    ) -> None:
        # Given: the active semantic layout specification bytes.
        candidate = json.loads((_ROOT / _LAYOUT).read_bytes())
        installed = (_ROOT / "spec/python-package-layout.json").read_bytes()
        # When: the existing real ownership and dependency scanner consumes that explicit document.
        findings = _findings(candidate)
        # Then: metadata has narrow owners and installed protected bytes stay unchanged.
        assert findings == ()
        assert (_ROOT / "spec/python-package-layout.json").read_bytes() == installed

    def should_reject_the_source_reader_when_a_git_symbol_belongs_to_another_leaf(
        self,
    ) -> None:
        # Given: an explicit copy with one selected Git-symbol owner crossed to another leaf.
        document = deepcopy(json.loads((_ROOT / _LAYOUT).read_bytes()))
        block = document["shared_numeric_family_designation"]
        for row in block["permitted_canonical_import_owners"]:
            if (
                row["module"] == "kamerton_canonical.runner.suite.generation_source"
                and row["symbol"] == "verified_input_tree"
            ):
                row["consumer_paths"] = [
                    "src/python/shared/src/kamerton_python_shared/runner/record_projection.py"
                ]
        # When: the unchanged scanner observes the real source_identity.py import.
        findings = _findings(document)
        # Then: package-wide or facade-wide admission cannot hide an unowned metadata symbol.
        assert any(
            finding.rule_id == "ARCH_EDGE_UNCLASSIFIED"
            and finding.path == "src/python/shared/src/kamerton_python_shared/source_identity.py"
            and finding.target is not None
            and finding.target.name.endswith(".verified_input_tree")
            for finding in findings
        )
