"""Shared Rust/C++ compiler Make decoding; no compiler, shell or filesystem discovery."""

from __future__ import annotations

import pytest
from kamerton_smoke.make_dependencies import parse_make_dependencies
from kamerton_smoke.source_inputs import SourceInputError


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        pytest.param(
            "out: source.rs header.hpp\n", ("source.rs", "header.hpp"), id="ordinary-rule"
        ),
        pytest.param(r"out: first\ header.hpp", ("first header.hpp",), id="escaped-space"),
        pytest.param("out: first\\\theader.hpp", ("first\theader.hpp",), id="escaped-tab"),
        pytest.param(r"out: dollar$$.hpp", ("dollar$.hpp",), id="literal-dollar"),
        pytest.param(r"out: dollars$$$$.hpp", ("dollars$$.hpp",), id="two-literal-dollars"),
        pytest.param(r"out: escaped\#hash.hpp", ("escaped#hash.hpp",), id="escaped-hash"),
        pytest.param(r"out: bare\path.hpp", (r"bare\path.hpp",), id="bare-backslash"),
        pytest.param(r"out: bare\\path.hpp", (r"bare\\path.hpp",), id="two-bare-backslashes"),
        pytest.param(r"out: path\\\ space.hpp", ("path\\ space.hpp",), id="backslash-before-space"),
        pytest.param(r"out: path\\ next.hpp", (r"path\\", "next.hpp"), id="even-slashes-delimit"),
        pytest.param(r"out: path\\#hash.hpp", (r"path\#hash.hpp",), id="compiler-hash-escaping"),
        pytest.param(
            "out: \"double\".hpp 'single'.hpp",
            ('"double".hpp', "'single'.hpp"),
            id="literal-quotes",
        ),
        pytest.param(r"out: slash\"quote.hpp", (r"slash\"quote.hpp",), id="backslash-before-quote"),
        pytest.param(
            "out: first.hpp \\\n second.hpp\n", ("first.hpp", "second.hpp"), id="continuation"
        ),
        pytest.param(
            "out: first.hpp \\\r\n second.hpp\r\n",
            ("first.hpp", "second.hpp"),
            id="crlf-continuation",
        ),
        pytest.param(
            "out: source.rs\nsource.rs:\n# env-dep: VALUE=$raw\n",
            ("source.rs",),
            id="rust-phony-metadata",
        ),
    ],
)
def test_should_preserve_literal_filenames_when_compiler_make_escaping_is_decoded(
    payload: str, expected: tuple[str, ...]
) -> None:
    # Given: compiler Make syntax rather than shell quoting or a maintained input roster.
    # When: both native families use the same decoder without invoking a tool.
    observed = parse_make_dependencies(payload)
    # Then: spaces, hashes, dollars, quotes and ordinary backslashes retain their actual meaning.
    assert observed == expected


def test_should_validate_each_target_when_host_and_device_rules_share_one_payload() -> None:
    # Given: two emitted frontend rules, including an escaped target colon and a dollar filename.
    payload = "scope\\:inputs: host.cpp common.hpp\nscope\\:inputs: device.cpp device$$.hpp\n"
    # When: C++ requires that every rule belongs to the exact requested target.
    observed = parse_make_dependencies(payload, expected_target="scope:inputs")
    # Then: no frontend rule is silently lost and the target is not split at an escaped colon.
    assert observed == ("host.cpp", "common.hpp", "device.cpp", "device$.hpp")


@pytest.mark.parametrize(
    ("payload", "target"),
    [
        pytest.param("missing separator", None, id="missing-separator"),
        pytest.param(": source.rs", None, id="missing-target"),
        pytest.param("out: ", None, id="missing-inputs"),
        pytest.param("out: $variable", None, id="make-variable"),
        pytest.param("out: odd$$$dollar", None, id="unpaired-dollar"),
        pytest.param("out: source.rs # hidden.hpp", None, id="unexpected-inline-comment"),
        pytest.param("out: source.rs; command", None, id="unexpected-recipe"),
        pytest.param("out: source.rs | order.hpp", None, id="order-only-syntax"),
        pytest.param("out: source\0.rs", None, id="nul-input"),
        pytest.param("out: source\r.rs", None, id="bare-carriage-return"),
        pytest.param("other: source.cpp", "expected", id="foreign-target"),
        pytest.param("expected other: source.cpp", "expected", id="ambiguous-targets"),
        pytest.param(
            "expected: source.cpp\nother: device.hpp", "expected", id="foreign-second-rule"
        ),
        pytest.param(
            "# __CLANG_OFFLOAD_BUNDLE____START__ device\nexpected: host.cpp",
            "expected",
            id="offload-bundle-is-not-complete",
        ),
    ],
)
def test_should_refuse_unsupported_output_when_compiler_dependency_proof_is_not_exact(
    payload: str, target: str | None
) -> None:
    # Given: ambiguous expansion, incomplete offload output or a foreign target instead of a rule.
    # When: the common decoder applies the selected native target's proof boundary.
    with pytest.raises(SourceInputError, match="compiler dep-info syntax is unsupported"):
        # Then: unsupported output never becomes an empty or silently reduced source identity.
        parse_make_dependencies(payload, expected_target=target)
