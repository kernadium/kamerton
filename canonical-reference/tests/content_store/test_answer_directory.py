"""Physical answer placement never changes logical identity or source-registry placement."""

from pathlib import Path

import pytest

from kamerton_canonical.runner.current_answers.placement import (
    ANSWER_ROOTS,
    AnswerDirectoryError,
    answer_directory,
)


@pytest.mark.parametrize(
    "logical_root",
    (
        pytest.param(ANSWER_ROOTS[0], id="suite"),
        pytest.param(ANSWER_ROOTS[1], id="compact-centers"),
    ),
)
def test_should_use_source_answers_when_no_override_is_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, logical_root: str
) -> None:
    # Given: current answer data under the actual source root, without an override.
    monkeypatch.delenv("KAMERTON_ANSWERS_ROOT", raising=False)
    directory = tmp_path / logical_root
    directory.mkdir(parents=True)
    # When: the existing logical store name is located.
    result = answer_directory(tmp_path, logical_root)
    # Then: no data is generated, renamed or redirected away from that source root.
    assert result == directory


@pytest.mark.parametrize(
    "logical_root",
    (
        pytest.param(ANSWER_ROOTS[0], id="suite"),
        pytest.param(ANSWER_ROOTS[1], id="compact-centers"),
    ),
)
def test_should_use_external_answers_when_an_absolute_override_is_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, logical_root: str
) -> None:
    # Given: source registries and separately extracted data, with no source-local answers.
    source = tmp_path / "source"
    source.mkdir()
    registry = source / "spec/assets/tolerance/calibration.json"
    registry.parent.mkdir(parents=True)
    registry.write_bytes(b"source-owned registry")
    external = tmp_path / "answers"
    directory = external / logical_root
    directory.mkdir(parents=True)
    monkeypatch.setenv("KAMERTON_ANSWERS_ROOT", str(external))
    # When: only the physical answer store is selected.
    result = answer_directory(source, logical_root)
    # Then: the source registry remains under source, not copied into the answer directory.
    assert result == directory
    assert registry.read_bytes() == b"source-owned registry"
    assert not (external / "spec").exists()


@pytest.mark.parametrize(
    "override",
    (pytest.param("", id="empty"), pytest.param("relative", id="relative")),
)
def test_should_refuse_invalid_override_when_source_answers_are_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: str
) -> None:
    # Given: a usable source-local store and an invalid explicit override.
    (tmp_path / ANSWER_ROOTS[0]).mkdir(parents=True)
    monkeypatch.setenv("KAMERTON_ANSWERS_ROOT", override)
    # When: locating data with that explicit selection.
    # Then: it refuses instead of silently borrowing the source-local store.
    with pytest.raises(AnswerDirectoryError, match="absolute"):
        answer_directory(tmp_path, ANSWER_ROOTS[0])


def test_should_refuse_missing_override_when_source_answers_are_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: complete source-local data but an explicitly selected missing store.
    (tmp_path / ANSWER_ROOTS[0]).mkdir(parents=True)
    monkeypatch.setenv("KAMERTON_ANSWERS_ROOT", str(tmp_path / "missing"))
    # When: the configured external store is opened.
    # Then: no fallback converts missing external data into success.
    with pytest.raises(FileNotFoundError):
        answer_directory(tmp_path, ANSWER_ROOTS[0])


def test_should_refuse_symlink_when_a_store_parent_is_redirected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an external root whose docs parent is a symlink to another location.
    external = tmp_path / "answers"
    outside = tmp_path / "outside"
    (outside / "evidence/goldens/v1").mkdir(parents=True)
    external.mkdir()
    (external / "docs").symlink_to(outside, target_is_directory=True)
    monkeypatch.setenv("KAMERTON_ANSWERS_ROOT", str(external))
    # When: selecting an otherwise valid logical root through that parent.
    # Then: existing no-symlink custody is not weakened by physical relocation.
    with pytest.raises(AnswerDirectoryError, match="without symlinks"):
        answer_directory(tmp_path, ANSWER_ROOTS[0])


@pytest.mark.parametrize(
    "logical_root",
    (
        pytest.param("docs/notes/unknown-store", id="outside-docs-evidence"),
        pytest.param("docs/evidence/unknown-store", id="unknown-docs-evidence-store"),
        pytest.param("spec/assets/tolerance/calibration.json", id="source-registry"),
        pytest.param("../outside", id="escape"),
    ),
)
def test_should_refuse_foreign_root_when_only_current_answer_stores_are_allowed(
    tmp_path: Path, logical_root: str
) -> None:
    # Given: a path outside the two current answer-data stores.
    # When: asking the answer locator to redirect that path.
    # Then: neither source policy nor an arbitrary docs path becomes answer data.
    with pytest.raises(AnswerDirectoryError, match="outside"):
        answer_directory(tmp_path, logical_root)
