"""Final-byte capture guards, independent of engine execution and stochastic clocks."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from kamerton_benchmark import jsonio
from kamerton_benchmark.jsonio import BenchmarkError, canonical_json_bytes
from kamerton_benchmark.storage import completion_bytes
from kamerton_benchmark.storage.completion_bytes import (
    CompletionReadPlan,
    open_completion_directory,
    prepare_completion,
    verify_captured_identity,
)


@pytest.fixture
def admitted_completion(tmp_path: Path) -> Iterator[tuple[CompletionReadPlan, Path]]:
    (tmp_path / "outputs").mkdir()
    (tmp_path / "request.json").write_bytes(
        canonical_json_bytes(
            {
                "expected_outputs": [{"path": "outputs/state"}],
                "inputs": [{"path": "secret-input"}],
            }
        )
    )
    (tmp_path / "secret-input").write_bytes(b"TEST_ONLY_UNREAD_INPUT")
    (tmp_path / "outputs/state").write_bytes(b"TEST_ONLY_FINAL_STATE")
    (tmp_path / "outputs/report.json").write_bytes(b'{"untrusted_path":"../secret-input"}')
    root_fd = open_completion_directory(tmp_path)
    plan = prepare_completion(root_fd)
    try:
        yield plan, tmp_path
    finally:
        plan.close()
        os.close(root_fd)


def test_should_read_only_admitted_outputs_when_final_bytes_are_consumed(
    admitted_completion: tuple[CompletionReadPlan, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: admitted paths, a hostile unparsed report, and forbidden verification hooks.
    plan, root = admitted_completion
    original_reader = jsonio.read_regular_descriptor
    reads: list[str] = []

    def read(
        descriptor: int,
        *,
        maximum_bytes: int | None = None,
        description: str | None = None,
    ) -> bytes:
        reads.append(str(Path(f"/proc/self/fd/{descriptor}").readlink()))
        return original_reader(descriptor, maximum_bytes=maximum_bytes, description=description)

    def forbidden(*_arguments: object, **_keywords: object) -> None:
        pytest.fail("hashing or JSON parsing occurred during final-byte consumption")

    monkeypatch.setattr(completion_bytes, "read_regular_descriptor", read)
    monkeypatch.setattr(completion_bytes, "sha256_bytes", forbidden)
    monkeypatch.setattr(completion_bytes, "parse_json_bytes", forbidden)
    # When: the bounded final-byte phase consumes the admitted outputs and report.
    completed = plan.consume()
    # Then: no request/input reread or untrusted report path enters that phase.
    assert reads == [str(root / "outputs/state"), str(root / "outputs/report.json")]
    assert [file.path for file in completed.files] == ["outputs/state", "outputs/report.json"]
    assert completed.request.payload == (root / "request.json").read_bytes()


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("write", id="write"),
        pytest.param("replace", id="replace"),
        pytest.param("symlink", id="symlink"),
        pytest.param("missing", id="missing"),
    ],
)
def test_should_reject_changed_identity_when_consumed_output_is_mutated(
    admitted_completion: tuple[CompletionReadPlan, Path],
    mutation: str,
) -> None:
    # Given: bytes already captured from an authenticated, singly-linked output inode.
    plan, root = admitted_completion
    completed = plan.consume()
    captured = completed.files[0]
    output = root / captured.path
    # When: a post-consumption write, replacement, symlink, or disappearance is checked.
    if mutation == "write":
        output.write_bytes(b"TEST_ONLY_CHANGED_STATE")
    else:
        output.unlink()
        if mutation == "replace":
            output.write_bytes(captured.payload)
        elif mutation == "symlink":
            output.symlink_to(root / "secret-input")
    with pytest.raises(BenchmarkError) as caught:
        verify_captured_identity(captured)
    # Then: captured bytes remain original and the identity change cannot authenticate.
    assert captured.payload == b"TEST_ONLY_FINAL_STATE"
    assert caught.value.code == "BENCH_TRAIN_ARTIFACT"


def test_should_read_retained_inode_when_output_path_changes_during_consumption(
    admitted_completion: tuple[CompletionReadPlan, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a reader that replaces the output path after its descriptor is opened.
    plan, root = admitted_completion
    original_reader = jsonio.read_regular_descriptor
    observed: list[bytes] = []

    def swap_and_read(
        descriptor: int,
        *,
        maximum_bytes: int | None = None,
        description: str | None = None,
    ) -> bytes:
        output = root / "outputs/state"
        output.rename(root / "retained-original-state")
        output.write_bytes(b"TEST_ONLY_REPLACEMENT")
        payload = original_reader(descriptor, maximum_bytes=maximum_bytes, description=description)
        observed.append(payload)
        return payload

    monkeypatch.setattr(completion_bytes, "read_regular_descriptor", swap_and_read)
    # When: final consumption reads the retained descriptor and checks live identity.
    with pytest.raises(BenchmarkError) as caught:
        plan.consume()
    # Then: it read the original inode but refused its now-replaced path.
    assert observed == [b"TEST_ONLY_FINAL_STATE"]
    assert caught.value.code == "BENCH_TRAIN_ARTIFACT"


def test_should_enforce_existing_byte_limit_when_final_output_exceeds_budget(
    admitted_completion: tuple[CompletionReadPlan, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an admitted output exceeding a reduced test-only instance of the existing limit.
    plan, _root = admitted_completion
    monkeypatch.setattr(jsonio, "MAXIMUM_JSON_BYTES", 4)
    # When: final consumption uses the unchanged bounded descriptor reader.
    with pytest.raises(BenchmarkError) as caught:
        plan.consume()
    # Then: the existing byte-budget refusal remains mandatory.
    assert caught.value.code == "BENCH_JSON_SIZE"


@pytest.mark.parametrize(
    "path",
    [
        pytest.param("../secret-input", id="traversal"),
        pytest.param("/outputs/state", id="absolute"),
        pytest.param("outputs/report.json", id="duplicate-report"),
    ],
)
def test_should_refuse_unconfined_location_when_request_declares_final_output(
    tmp_path: Path,
    path: str,
) -> None:
    # Given: a request attempting traversal, an absolute path, or a duplicate report location.
    (tmp_path / "request.json").write_bytes(
        canonical_json_bytes(
            {
                "expected_outputs": [{"path": path}],
            }
        )
    )
    root_fd = open_completion_directory(tmp_path)
    try:
        # When: output locations are admitted before any invocation can start.
        with pytest.raises(BenchmarkError) as caught:
            prepare_completion(root_fd)
    finally:
        os.close(root_fd)
    # Then: no unconfined or duplicate location reaches byte consumption.
    assert caught.value.code == "BENCH_PATH"
