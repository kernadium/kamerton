"""Real-Git checks for one Python-family producer and the harness join."""

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from kamerton_benchmark.runtime.source_binding import capture_source_binding
from python_producer_source_test_support import (
    SOURCE_ROOTS,
    VERSIONS_PATH,
    commit,
    git,
    source_fixture,
)
from python_producer_versions_test_support import synthetic_producer_versions

_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def source_identity(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the actual family metadata helper through a scoped test-only source doorway."""
    monkeypatch.syspath_prepend(str(_ROOT / "src/python/shared/src"))
    return importlib.import_module("kamerton_python_shared.source_identity")


class WhenPythonProducerMetadataUsesTheExistingInputTree:
    @pytest.mark.parametrize(
        "mutation",
        ("missing", "extra", "paths"),
        ids=("missing-version-keys", "unknown-declaration-field", "undeclared-manual-paths"),
    )
    def should_refuse_unknown_declaration_fields_when_native_discovery_owns_the_read_set(
        self, source_identity: ModuleType, tmp_path: Path, mutation: str
    ) -> None:
        # Given: actual committed native inputs with one malformed two-field declaration.
        source_fixture(tmp_path)
        path = tmp_path / "spec/python-package-layout.json"
        document = json.loads(path.read_bytes())
        declaration = document["consumed_inputs"]["python_triton"]
        if mutation == "missing":
            declaration.pop("version_keys")
        elif mutation == "extra":
            declaration["unknown"] = "not a source input declaration"
        else:
            declaration["paths"] = ["unverified-manual-source.py"]
        path.write_text(json.dumps(document), encoding="utf-8")
        commit(tmp_path)
        # When: the producer captures its discovered input tree and validates source metadata.
        # Then: missing, extra or undeclared manual inputs cannot change the closed declaration API.
        with pytest.raises((RuntimeError, ValueError), match=r"declaration|metadata|input"):
            source_identity.producer_source_metadata(tmp_path, "python_triton", SOURCE_ROOTS)

    def should_join_the_actual_harness_tree_and_versions_without_claiming_publication(
        self, source_identity: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: exact committed leaves, metadata and one lock, plus an unconsumed rule.
        paths = source_fixture(tmp_path)
        monkeypatch.delenv("KAMERTON_SOURCE_TREE", raising=False)
        monkeypatch.delenv("KAMERTON_SOURCE_COMMIT", raising=False)
        # When: both real owners independently capture the same explicit input closure.
        source, versions = source_identity.producer_source_metadata(
            tmp_path, "python_triton", SOURCE_ROOTS
        )
        binding = capture_source_binding(tmp_path, "python_triton")
        # Then: the existing Git tree and selected three maps agree; HEAD is not a public claim.
        assert source == {
            "commit": None,
            "tree": binding["source_tree"],
            "roots": sorted(SOURCE_ROOTS),
        }
        assert binding["source_input_paths"] == list(paths)
        assert source["tree"] != git(tmp_path, "rev-parse", "HEAD^{tree}")
        assert versions == synthetic_producer_versions()
        assert all(binding[key] == value for key, value in versions.document().items())
        assert "diagnostic_capture" not in dict(versions.file_format_versions)
        assert "suite_manifest" not in dict(versions.file_format_versions)

    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("dirty", id="changed-used-leaf"),
            pytest.param("missing", id="missing-used-leaf"),
            pytest.param("untracked", id="untracked-project-leaf"),
            pytest.param("ignored", id="ignored-project-leaf"),
        ),
    )
    def should_refuse_unresolved_project_inputs_before_a_producer_is_published(
        self, source_identity: ModuleType, tmp_path: Path, mutation: str
    ) -> None:
        # Given: a real committed fixture with exactly one unresolved consumed-source condition.
        source_fixture(tmp_path)
        path = tmp_path / SOURCE_ROOTS[0] / "fixture.py"
        if mutation == "dirty":
            path.write_bytes(b"# changed used source\n")
        elif mutation == "missing":
            path.unlink()
        else:
            if mutation == "ignored":
                (tmp_path / ".gitignore").write_text("extra.py\n")
                commit(tmp_path)
            path.with_name("extra.py").write_bytes(b"# unresolved source\n")
        # When: the actual family input reader authenticates source bytes.
        # Then: no current identity is synthesized from a stale or incomplete tree.
        with pytest.raises((RuntimeError, ValueError), match=r"producer source|consumed input"):
            source_identity.producer_source_metadata(tmp_path, "python_triton", SOURCE_ROOTS)

    def should_keep_meaning_and_tree_when_only_an_unconsumed_rule_changes(
        self, source_identity: ModuleType, tmp_path: Path
    ) -> None:
        # Given: one measured synthetic input tree.
        source_fixture(tmp_path)
        before = source_identity.producer_source_metadata(tmp_path, "python_triton", SOURCE_ROOTS)
        # When: a rule not read by this synthetic producer is changed without committing it.
        (tmp_path / "spec/decisions/GRAPH-001.json").write_text('{"unconsumed_rule_fixture":false}')
        # Then: neither a blanket decision hash nor a whole-checkout identity invalidates meaning.
        after_source, after_versions = source_identity.producer_source_metadata(
            tmp_path, "python_triton", SOURCE_ROOTS
        )
        assert after_source == before[0]
        assert after_versions == before[1]

    def should_discover_a_new_owned_module_without_editing_a_source_inventory(
        self, source_identity: ModuleType, tmp_path: Path
    ) -> None:
        # Given: real committed inputs and one ordinary new module under the native source owner.
        source_fixture(tmp_path)
        before, versions = source_identity.producer_source_metadata(
            tmp_path, "python_triton", SOURCE_ROOTS
        )
        path = tmp_path / SOURCE_ROOTS[1] / "new_owned_helper.py"
        path.write_text("def describe_source() -> str:\n    return 'owned helper'\n")
        commit(tmp_path)
        # When: native project discovery captures the new commit without a path-list edit.
        after, observed_versions = source_identity.producer_source_metadata(
            tmp_path, "python_triton", SOURCE_ROOTS
        )
        paths = source_identity.producer_source_paths(tmp_path, "python_triton")
        # Then: its source identity changes, the helper is included and meanings stay the same.
        assert path.relative_to(tmp_path).as_posix() in paths
        assert before["tree"] != after["tree"]
        assert before["commit"] is after["commit"] is None
        assert observed_versions == versions

    @pytest.mark.parametrize(
        "claim",
        (
            pytest.param("tree", id="forged-environment-tree"),
            pytest.param("commit", id="nonmatching-public-commit"),
        ),
    )
    def should_treat_environment_locators_as_claims_not_source_proof(
        self,
        source_identity: ModuleType,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        claim: str,
    ) -> None:
        # Given: an original commit and then a distinct current consumed-source commit.
        source_fixture(tmp_path)
        original = git(tmp_path, "rev-parse", "HEAD")
        (tmp_path / SOURCE_ROOTS[0] / "fixture.py").write_text("# changed committed source\n")
        commit(tmp_path)
        name = "KAMERTON_SOURCE_TREE" if claim == "tree" else "KAMERTON_SOURCE_COMMIT"
        monkeypatch.setenv(name, "0" * 40 if claim == "tree" else original)
        # When: the real primitive measures actual bytes independently of that locator.
        # Then: a mismatch refuses instead of trusting the environment or substituting HEAD.
        with pytest.raises(
            RuntimeError, match=r"source claim differs|explicit public source differs"
        ):
            source_identity.producer_source_metadata(tmp_path, "python_triton", SOURCE_ROOTS)

    def should_allow_only_an_explicit_public_commit_containing_the_same_input_tree(
        self, source_identity: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the source owner expressly supplied one actual matching public locator.
        source_fixture(tmp_path)
        public = git(tmp_path, "rev-parse", "HEAD")
        monkeypatch.setenv("KAMERTON_SOURCE_COMMIT", public)
        # When: family and harness authenticate this same locator against their captured closure.
        source, _ = source_identity.producer_source_metadata(
            tmp_path, "python_triton", SOURCE_ROOTS
        )
        binding = capture_source_binding(tmp_path, "python_triton", public_commit=public)
        # Then: the explicit locator survives only with the identical measured input tree.
        assert source["commit"] == binding["source_commit"] == public
        assert source["tree"] == binding["source_tree"]

    def should_refuse_an_unknown_semantic_key_instead_of_adding_a_version_default(
        self, source_identity: ModuleType, tmp_path: Path
    ) -> None:
        # Given: a committed declaration asking the one neutral value owner for an unknown meaning.
        source_fixture(tmp_path)
        path = tmp_path / "spec/python-package-layout.json"
        document = json.loads(path.read_bytes())
        document["consumed_inputs"]["python_triton"]["version_keys"]["spec_versions"].append(
            "unknown_law"
        )
        document["consumed_inputs"]["python_triton"]["version_keys"]["spec_versions"].sort()
        path.write_text(json.dumps(document))
        commit(tmp_path)
        # When: the shared existing225 projection resolves the actual neutral input.
        # Then: no compatibility alias, whole-map adoption or guessed identifier is supplied.
        with pytest.raises(ValueError, match="unknown source-owned semantic version"):
            source_identity.producer_source_metadata(tmp_path, "python_triton", SOURCE_ROOTS)
        assert (tmp_path / VERSIONS_PATH).is_file()

    def should_refuse_a_late_loaded_project_module_not_in_the_declared_closure(
        self, source_identity: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a late project import with an otherwise correctly owned source origin.
        paths = source_fixture(tmp_path)
        module = ModuleType("late_project_fixture")
        module.__file__ = str(tmp_path / SOURCE_ROOTS[0] / "late.py")
        monkeypatch.setitem(sys.modules, module.__name__, module)
        # When: actual loaded project leaves are compared with the precise declaration.
        # Then: a valid package root alone cannot hide an omitted consumed file.
        with pytest.raises(RuntimeError, match="undeclared project input"):
            source_identity.require_declared_project_imports(tmp_path, paths, SOURCE_ROOTS)
