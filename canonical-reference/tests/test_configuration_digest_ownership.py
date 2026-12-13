"""Static ownership proof for the sole complete-record configuration digest behavior."""

import ast
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).parents[1] / "src" / "kamerton_canonical"
_ALLOWED_CALL_ARGUMENTS = {
    "configuration/codec.py": frozenset({"payload"}),
    "runner/tolerance_evidence/tolerance_variants.py": frozenset({"configuration_payload"}),
    "runner/scenarios/ordinary_forward.py": frozenset({"payload"}),
    "runner/optimizer_composition/optimizer_stored_comparison.py": frozenset(
        {"payload", "configuration_payload"}
    ),
    "runner/suite/suite_case_material.py": frozenset({"configuration_payload"}),
}


def _call_name(value: ast.expr) -> str | None:
    if isinstance(value, ast.Name):
        return value.id
    if isinstance(value, ast.Attribute):
        return value.attr
    return None


class WhenConfigurationDigestOwnershipIsInspected:
    def should_permit_only_complete_canonical_payload_call_sites(self) -> None:
        # Given: every canonical production module and the frozen digest caller allowlist
        observed: list[tuple[str, str]] = []
        nested_serializations: list[str] = []
        definitions: list[str] = []
        alternate_configuration_hashes: list[str] = []

        # When: definitions and calls are resolved from syntax rather than line layout
        for path in sorted(_PACKAGE_ROOT.rglob("*.py")):
            relative = path.relative_to(_PACKAGE_ROOT).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == "configuration_sha256":
                    definitions.append(relative)
                if not isinstance(node, ast.Call) or not node.args:
                    continue
                name = _call_name(node.func)
                argument = ast.unparse(node.args[0])
                if name == "configuration_sha256":
                    observed.append((relative, argument))
                    if any(
                        isinstance(child, ast.Call)
                        and _call_name(child.func) == "serialize_configuration"
                        for child in ast.walk(node.args[0])
                    ):
                        nested_serializations.append(relative)
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "hashlib"
                    and node.func.attr == "sha256"
                    and "configuration" in argument
                ):
                    alternate_configuration_hashes.append(f"{relative}:{argument}")

        # Then: one owner defines the behavior and every caller supplies complete owned bytes
        assert definitions == ["configuration/codec.py"]
        assert observed
        assert all(
            argument in _ALLOWED_CALL_ARGUMENTS.get(relative, frozenset())
            for relative, argument in observed
        )
        assert not nested_serializations
        assert alternate_configuration_hashes == [
            "configuration/codec.py:canonical_configuration_bytes",
            "configuration/model_identity.py:model_identity_bytes(configuration)",
            "optimizer/update/transaction_generation.py:configuration_payload",
        ]
