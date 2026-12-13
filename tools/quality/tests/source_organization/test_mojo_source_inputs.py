"""New build-provider controls; synthetic bindings are not Git/source proof."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[4]
_SOURCE = _ROOT / "tools/quality/src/kamerton_build/adapters/mojo_source_inputs.py"
_SPEC = importlib.util.spec_from_file_location("mojo_build_metadata", _SOURCE)
assert _SPEC is not None and _SPEC.loader is not None
metadata = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(metadata)


class BuildMetadataTests(unittest.TestCase):
    def test_should_declare_actual_subset_when_mojo_build_meanings_are_selected(self) -> None:
        # Given: the existing source-owned Mojo consumer.
        # When: its closed version-key declaration is inspected.
        # Then: only the actual initialization/reset/format meanings are consumed.
        self.assertEqual(
            metadata.VERSION_KEYS["spec_versions"],
            (
                "graph",
                "initialization",
                "neuron_reset_prng",
                "optimizer_age",
                "parameter_roles",
                "update_cohorts",
            ),
        )
        self.assertEqual(
            metadata.VERSION_KEYS["file_format_versions"],
            (
                "activation_cache",
                "case_manifest",
                "configuration",
                "gradient_snapshot",
                "initialization_record",
                "neuron_reset_event",
                "neuron_reset_generation_ledger",
                "optimizer_fp32",
                "optimizer_q8",
                "optimizer_state",
                "tensorpack",
            ),
        )
        self.assertEqual(metadata.VERSION_KEYS["protocol_versions"], ("engine",))

    def test_should_refuse_shipping_recipe_when_entry_or_formatter_is_unresolved(self) -> None:
        # Given: the current valid shipping recipe and isolated altered copies.
        root = _ROOT
        metadata.verify_shipping_recipe(root)
        # When: an entry or formatter configuration is changed independently.
        # Then: each unresolved input is refused before any source identity claim.
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory)
            makefile = fixture / "src/mojo/Makefile"
            makefile.parent.mkdir(parents=True)
            gates = fixture / "src/mojo/quality-gates.mk"
            original_makefile = (root / "src/mojo/Makefile").read_text()
            original_gates = (root / "src/mojo/quality-gates.mk").read_text()
            makefile.write_text(original_makefile)
            gates.write_text(original_gates.replace(metadata._ENTRY, "src/mojo/unresolved.mojo"))
            with self.assertRaisesRegex(ValueError, "shipping entry"):
                metadata.verify_shipping_recipe(fixture)
            gates.write_text(original_gates)
            makefile.write_text(
                original_makefile.replace("ryu-js-ffi/Cargo.toml", "other/Cargo.toml")
            )
            with self.assertRaisesRegex(ValueError, "shipping build configuration"):
                metadata.verify_shipping_recipe(fixture)

    def test_should_select_consumed_meanings_when_core_carrier_has_unused_versions(self) -> None:
        # Given: a canonical core carrier with the actual selected meanings.
        # When: extra meanings are present or a required meaning is removed.
        # Then: projection excludes unused keys and refuses a missing consumed key.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / metadata.VERSION_PATH
            path.parent.mkdir(parents=True)
            core = {
                category: {name: "unit_" + name + "_v1" for name in names}
                for category, names in metadata.VERSION_KEYS.items()
            }
            core["file_format_versions"]["diagnostic_capture"] = "unit_diagnostic_v1"
            core["file_format_versions"]["suite_manifest"] = "unit_suite_v1"
            path.write_bytes(metadata.canonical_bytes(core))
            selected, original = metadata.consumed_versions(root)
            self.assertNotIn("diagnostic_capture", selected["file_format_versions"])
            self.assertNotIn("suite_manifest", selected["file_format_versions"])
            self.assertEqual(original, core)
            self.assertEqual(path.read_bytes(), metadata.canonical_bytes(core))
            del core["spec_versions"]["graph"]
            path.write_bytes(metadata.canonical_bytes(core))
            with self.assertRaises(ValueError):
                metadata.consumed_versions(root)

    def _folder_declaration(
        self, static_paths: tuple[str, ...], source_folders: tuple[str, ...]
    ) -> dict[str, object]:
        return {
            "formatter_workspace": "src/rust/Cargo.toml",
            "source_folders": list(source_folders),
            "static_paths": list(static_paths),
            **metadata.version_declaration(),
        }

    def test_should_keep_commit_private_when_shared_verified_tree_is_consumed(self) -> None:
        # Given: explicit synthetic source objects, not a claim of native Git proof.
        # When: the existing producer consumes the shared tree verifier.
        # Then: its actual paths are verified and no private commit becomes public.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = ("spec/mojo-package-layout.json", "src/mojo/kamerton_mojo/kernels/unit.mojo")
            versions: dict[str, dict[str, str]] = {
                category: {} for category in metadata.VERSION_KEYS
            }
            declaration = self._folder_declaration(
                ("spec/mojo-package-layout.json",), ("src/mojo/kamerton_mojo/kernels",)
            )
            layout = root / paths[0]
            layout.parent.mkdir(parents=True)
            layout.write_text(json.dumps({"consumed_inputs": {"mojo": declaration}}))
            observed = SimpleNamespace(tree="a" * 40, commit="private-internal-commit")
            with (
                patch.object(metadata, "consumed_versions", return_value=(versions, versions)),
                patch.object(metadata, "shipping_inputs", return_value=paths),
                patch.object(metadata, "verified_input_tree", return_value=observed) as verifier,
            ):
                value = metadata.build_metadata(root)
            verifier.assert_called_once_with(root, paths)
            self.assertEqual(
                value["source"], {"commit": None, "roots": list(paths), "tree": "a" * 40}
            )
            self.assertNotIn(b"private-internal-commit", metadata.canonical_bytes(value))

    def test_should_refuse_identity_claim_when_shipping_declaration_has_drifted(self) -> None:
        # Given: a synthetic declaration inconsistent with the actual shipping inputs.
        # When: the metadata producer validates that declaration.
        # Then: it refuses before invoking the identity builder.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "spec/mojo-package-layout.json"
            path.parent.mkdir(parents=True)
            versions: dict[str, dict[str, str]] = {
                category: {} for category in metadata.VERSION_KEYS
            }
            declaration = self._folder_declaration(("wrong",), ("src/mojo/kamerton_mojo/kernels",))
            path.write_text(json.dumps({"consumed_inputs": {"mojo": declaration}}))
            with (
                patch.object(metadata, "consumed_versions", return_value=(versions, versions)),
                patch.object(metadata, "shipping_inputs", return_value=("actual",)),
                patch.object(metadata, "verified_input_tree") as verifier,
                self.assertRaisesRegex(ValueError, "actual shipping build inputs"),
            ):
                metadata.build_metadata(root)
            verifier.assert_not_called()

    def test_should_refuse_public_snapshot_when_consumed_tree_does_not_match(self) -> None:
        # Given: distinct synthetic actual and public input trees.
        # When: a public snapshot is requested through the existing producer.
        # Then: the mismatch is refused after exact public-revision verification.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = ("spec/mojo-package-layout.json",)
            versions: dict[str, dict[str, str]] = {
                category: {} for category in metadata.VERSION_KEYS
            }
            path = root / paths[0]
            path.parent.mkdir(parents=True)
            declaration = self._folder_declaration(paths, ("src/mojo/kamerton_mojo/kernels",))
            path.write_text(json.dumps({"consumed_inputs": {"mojo": declaration}}))
            with (
                patch.object(metadata, "consumed_versions", return_value=(versions, versions)),
                patch.object(metadata, "shipping_inputs", return_value=paths),
                patch.object(
                    metadata,
                    "verified_input_tree",
                    side_effect=[SimpleNamespace(tree="a" * 40), SimpleNamespace(tree="b" * 40)],
                ) as verifier,
                self.assertRaisesRegex(ValueError, "public snapshot"),
            ):
                metadata.build_metadata(root, public_commit="c" * 40)
            self.assertEqual(
                verifier.call_args.kwargs, {"revision": "c" * 40, "verify_worktree": False}
            )

    def test_should_exclude_unconsumed_unions_when_actual_shipping_inputs_are_resolved(
        self,
    ) -> None:
        # Given: the actual configured shipping source and build-tool declaration.
        root = _ROOT
        # When: the existing resolver walks its exact inputs.
        paths = metadata.shipping_inputs(root)
        # Then: the real provider is consumed without a test, rule or tooling union.
        self.assertEqual(paths, tuple(sorted(set(paths), key=lambda path: path.encode())))
        self.assertIn(metadata.VERSION_PATH, paths)
        self.assertIn("tools/quality/src/kamerton_build/adapters/mojo_source_inputs.py", paths)
        self.assertIn("src/rust/ryu-js-ffi/src/lib.rs", paths)
        self.assertIn(
            "src/mojo/kamerton_mojo/runner/snapshot/snapshot_consumed_versions.mojo", paths
        )
        self.assertFalse(
            any(path.startswith(("src/mojo/tests/", "spec/decisions/")) for path in paths)
        )
        self.assertEqual(
            [path for path in paths if path.startswith("tools/quality/")],
            ["tools/quality/src/kamerton_build/adapters/mojo_source_inputs.py"],
        )
        self.assertEqual(
            [path for path in paths if path.startswith("src/rust/") and path.endswith(".rs")],
            ["src/rust/ryu-js-ffi/src/lib.rs"],
        )

    def test_should_authenticate_live_layout_when_mojo_folder_ownership_is_enabled(
        self,
    ) -> None:
        # Given: the live folder-owned Mojo layout and actual shipping inputs.
        root = _ROOT
        layout = json.loads((root / "spec/mojo-package-layout.json").read_bytes())
        declared = layout["consumed_inputs"]["mojo"]
        self.assertIn("source_folders", declared)
        self.assertNotIn("paths", declared)
        baseline = metadata.shipping_inputs(root)
        # When: folder-level validation evaluates both the real closure and an added unified kernel.
        metadata.validate_mojo_consumed_inputs(
            root,
            layout,
            baseline,
            expected_versions=metadata.version_declaration(),
        )
        extended = tuple(
            sorted(
                {
                    *baseline,
                    "src/mojo/kamerton_mojo/kernels/unified/__init__.mojo",
                    "src/mojo/kamerton_mojo/kernels/unified/forward_kernels.mojo",
                },
                key=lambda item: item.encode("utf-8"),
            )
        )
        metadata.validate_mojo_consumed_inputs(
            root,
            layout,
            extended,
            expected_versions=metadata.version_declaration(),
        )
        # Then: the live closure and a new kernel inside a declared folder both pass.
        self.assertGreater(len(extended), len(baseline))

    def test_should_refuse_invalid_folder_or_flat_paths_when_mojo_inputs_are_validated(
        self,
    ) -> None:
        # Given: a copy of the live folder-owned Mojo layout.
        root = _ROOT
        layout = json.loads((root / "spec/mojo-package-layout.json").read_bytes())
        baseline = metadata.shipping_inputs(root)
        # When: an undeclared file, broad root, flat paths declaration, or missing anchor arrives.
        # Then: each defect is refused with its exact validation error.
        for rogue in (
            "src/mojo/kamerton_mojo/rogue/hack.mojo",
            "src/mojo/kamerton_mojo/stray.mojo",
            "src/mojo/rogue/hack.mojo",
            "src/rust/optimized/src/lib.rs",
        ):
            with self.assertRaisesRegex(ValueError, "outside declared folder ownership"):
                metadata.validate_mojo_consumed_inputs(
                    root,
                    layout,
                    (*baseline, rogue),
                    expected_versions=metadata.version_declaration(),
                )
        for bad_folder, expected_match in (
            ("src/mojo", "invalid or too broad"),
            ("src/mojo/kamerton_mojo", "invalid or too broad"),
            ("src/mojo/tests", "production directory"),
            ("src/mojo/kamerton_mojo/rogue", "not a declared facade or shared root"),
        ):
            mutated = json.loads(json.dumps(layout))
            mutated["consumed_inputs"]["mojo"]["source_folders"] = sorted(
                {*mutated["consumed_inputs"]["mojo"]["source_folders"], bad_folder},
                key=lambda item: item.encode("utf-8"),
            )
            with self.assertRaisesRegex(ValueError, expected_match):
                metadata.validate_mojo_consumed_inputs(
                    root,
                    mutated,
                    baseline,
                    expected_versions=metadata.version_declaration(),
                )
        flat_paths = json.loads(json.dumps(layout))
        flat_paths["consumed_inputs"]["mojo"] = {
            "paths": list(baseline),
            **metadata.version_declaration(),
        }
        with self.assertRaisesRegex(ValueError, "actual build meanings"):
            metadata.validate_mojo_consumed_inputs(
                root,
                flat_paths,
                baseline,
                expected_versions=metadata.version_declaration(),
            )
        with self.assertRaisesRegex(ValueError, "missing static"):
            metadata.validate_mojo_consumed_inputs(
                root,
                layout,
                tuple(path for path in baseline if path != "src/mojo/Makefile"),
                expected_versions=metadata.version_declaration(),
            )


if __name__ == "__main__":
    unittest.main()
