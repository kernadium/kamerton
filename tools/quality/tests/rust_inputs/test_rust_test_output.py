"""A Rust test route keeps every test name and result in its own command log."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from kamerton_build.adapters import rust_source_build

_FAILED_RUN = 101
_COMPILE = b"\n".join(
    json.dumps(row).encode()
    for row in (
        {"reason": "compiler-artifact", "package_id": "kamerton-cubecl"},
        {"reason": "build-finished", "success": True},
    )
)
_LIBTEST = (
    b"\nrunning 2 tests\n"
    b"test forward_cases::should_answer_when_valid ... ok\n"
    b"test forward_cases::should_refuse_when_invalid ... FAILED\n"
    b"\ntest result: FAILED. 1 passed; 1 failed\n"
)


def test_should_print_every_test_line_when_a_rust_test_route_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsysbinary: pytest.CaptureFixture[bytes]
) -> None:
    # Given: a test route whose Cargo stream compiles, then one test passes and one fails
    streams = {"compile.jsonl": (0, _COMPILE), "tests.log": (_FAILED_RUN, _COMPILE + _LIBTEST)}
    retained: list[Path] = []

    def execute(
        _root: Path, _command: list[str], path: Path, _engine: str, *, standalone_cpu: bool = False
    ) -> tuple[int, bytes]:
        assert not standalone_cpu
        code, payload = streams[path.name]
        path.write_bytes(payload)
        retained.append(path)
        return code, payload

    recipe = SimpleNamespace(command=["cargo", "test", "--locked", "--", "--test-threads=1"])
    binding = SimpleNamespace(encoded=b"{}", source=SimpleNamespace(tree="0" * 40))
    monkeypatch.setattr(rust_source_build, "load_recipe", lambda *_arguments, **_kwargs: recipe)
    monkeypatch.setattr(rust_source_build, "_discover", lambda *_arguments, **_kwargs: binding)
    monkeypatch.setattr(rust_source_build, "compiler_command", lambda command, _gate: list(command))
    monkeypatch.setattr(rust_source_build, "verify_final_inputs", lambda *_arguments: None)
    monkeypatch.setattr(rust_source_build, "_execute", execute)
    # When: the route runs
    code = rust_source_build.build(tmp_path, "rust_cubecl", 0, gate="test")
    # Then: the command's stdout carries every test line and the result, but not Cargo's compile
    # stream, and the whole stream stays in the retained tests.log
    printed = capsysbinary.readouterr().out
    assert code == _FAILED_RUN
    assert printed == _LIBTEST.lstrip(b"\n")
    assert retained[-1].read_bytes() == _COMPILE + _LIBTEST
