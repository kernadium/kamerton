"""Source controls for manual Pages dispatch and the hosted publication boundary."""

import hashlib
import re
import subprocess
from pathlib import Path

import pytest

_WORKFLOW = Path(__file__).resolve().parents[4] / ".github/workflows/pages.yml"
_SOURCE_REVISION = "a" * 40
_RESULTS_REVISION = "b" * 40
_EARLIER_SOURCE_REVISION = "c" * 40
_HW_LIMITS_BYTES = b'{"schema":"kamerton.hardware-probe-evidence/v1"}\n'
_RESULTS_ENV = {
    "RESULTS_REPOSITORY": "kernadium/kamerton-results",
    "RESULTS_REVISION": _RESULTS_REVISION,
}
_HW_LIMITS_ENV = {
    "RESULTS_HARDWARE_LIMITS_TAG": "v1.0",
    "RESULTS_HARDWARE_LIMITS_ASSET": "hardware-probe-evidence.json",
    "RESULTS_HARDWARE_LIMITS_SHA256": hashlib.sha256(_HW_LIMITS_BYTES).hexdigest(),
}
_BUILD_STUBS = r"""
git() {
    if [[ "$1 $2" == 'init --quiet' && -d "$3" && "$#" == 3 ]]; then
        printf '%s' "$3" > git-root
        return
    fi
    [[ "$1" == -C && "$2" == "$( < git-root)" ]] || return 91
    shift 2
    case "$*" in
        'remote add origin https://github.com/kernadium/kamerton-results.git') ;;
        "fetch --depth=1 --no-tags origin $RESULTS_REVISION")
            [[ "$GIT_TERMINAL_PROMPT" == 0 ]] || return 92
            printf '%s' "$RESULTS_REVISION" > fetched-revision
            ;;
        "checkout --quiet --detach $RESULTS_REVISION")
            [[ "$( < fetched-revision)" == "$RESULTS_REVISION" ]] || return 93
            ;;
        'rev-parse --verify HEAD') printf '%s' "$TEST_CHECKED_OUT" ;;
        *) return 94 ;;
    esac
}
gh() {
    prefix='release download v1.0 --repo example/docs --pattern'
    if [[ "$1 $2 $3 $4 $5 $6" == "$prefix" && "$8" == --output && "$#" == 9 ]]; then
        case "$7" in
            hardware-probe-evidence.json) cp hw-limits-fixture.json "$9" ;;
            *) return 95 ;;
        esac
    else
        return 95
    fi
}
"""
_DOCS_STUB = r"""#!/bin/bash
printf '%s\0' "$@" > "docs-call-${!#}"
if [[ "${!#}" == build ]]; then
    mkdir -p build/docs-site-pages
    printf 'test\n' > build/docs-site-pages/index.html
    printf 'test\n' > build/docs-site-pages/build-manifest.json
fi
"""


def _publishes_only_after_opt_in(source: str) -> bool:
    trigger = source.partition("\non:\n")[2].partition("\npermissions:")[0].splitlines()
    check = source.partition("\n  check-pages:\n")[2].partition("\n  deploy:\n")[0]
    deploy = source.partition("\n  deploy:\n")[2]
    return (
        [line for line in trigger if line and not line.startswith("        description: ")]
        == [
            "  workflow_dispatch:",
            "    inputs:",
            "      publish:",
            "        type: boolean",
            "        default: false",
        ]
        and check.partition("    if: >-\n")[2].partition("    needs: build\n")[0].split()
        == [
            "github.event_name",
            "==",
            "'workflow_dispatch'",
            "&&",
            "inputs.publish",
            "&&",
            "startsWith(github.ref,",
            "'refs/tags/v')",
            "&&",
            "toJSON(github.event.repository.private)",
            "==",
            "'false'",
        ]
        and "\n    needs: check-pages\n" in deploy
        and "\n    if:" not in deploy
        and source.count("pages: write") == source.count("id-token: write") == 1
        and source.count("uses: actions/deploy-pages@") == 1
        and "uses: actions/deploy-pages@" in deploy
    )


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    (
        pytest.param("", "", True, id="manual-public-release-only"),
        pytest.param("default: false", "default: true", False, id="default-publish"),
        pytest.param("on:\n", "on:\n  push:\n", False, id="push-trigger"),
        pytest.param(" && inputs.publish", "", False, id="missing-opt-in"),
        pytest.param("needs: check-pages", "needs: build", False, id="bypass-pages-gate"),
        pytest.param(
            "    needs: check-pages",
            "    if: always()\n    needs: check-pages",
            False,
            id="ignore-pages-gate",
        ),
    ),
)
def test_should_detect_publish_boundary_when_workflow_is_changed(
    before: str, after: str, expected: bool
) -> None:
    # Given: the actual workflow or an adjacent mutation to its publishing boundary.
    source = _WORKFLOW.read_text(encoding="utf-8")
    assert not before or source.count(before) == 1
    # When: testing the trigger, default, checks and deployment dependency together.
    actual = _publishes_only_after_opt_in(source.replace(before, after, 1))
    # Then: no push, default, or bypass can meet the source contract.
    assert actual is expected


@pytest.mark.parametrize(
    ("visibility", "pages_public", "pages_source", "status", "expected"),
    (
        pytest.param("public", "true", "workflow", 0, 0, id="enabled-public-pages"),
        pytest.param("private", "true", "workflow", 0, 1, id="private-repository"),
        pytest.param("internal", "true", "workflow", 0, 1, id="internal-repository"),
        pytest.param("public", "false", "workflow", 0, 1, id="private-pages"),
        pytest.param("public", "true", "legacy", 0, 1, id="branch-pages"),
        pytest.param("public", "true", "workflow", 4, 4, id="missing-pages"),
    ),
)
def test_should_fail_closed_when_pages_is_not_public_and_enabled(
    visibility: str, pages_public: str, pages_source: str, status: int, expected: int
) -> None:
    # Given: the actual hosted Bash body and a local gh stand-in with in-memory responses.
    match = re.search(
        r"      - name: Require a public repository[^\n]*\n.*?        run: \|\n"
        r"((?:          [^\n]*\n)+)",
        _WORKFLOW.read_text(encoding="utf-8"),
        re.DOTALL,
    )
    assert match is not None
    fixture = r"""
gh() {
    if [[ "$*" == "api repos/example/docs --jq .visibility" ]]; then
        printf '%s\n' "$repo_visibility"
    elif [[ "$1 $2 $3" == 'api repos/example/docs/pages --jq' &&
        "$4" == '[.public, .build_type] == [true, "workflow"]' ]]; then
        [[ "$pages_status" == 0 ]] || return "$pages_status"
        if [[ "$pages_public" == true && "$pages_source" == workflow ]]; then
            echo true
        else
            echo false
        fi
    else
        return 91
    fi
}
"""
    # When: Bash evaluates the real workflow gate without any network call.
    result = subprocess.run(
        ("bash", "-e", "-o", "pipefail", "-c", fixture + match[1]),
        env={
            "GITHUB_REPOSITORY": "example/docs",
            "repo_visibility": visibility,
            "pages_public": pages_public,
            "pages_source": pages_source,
            "pages_status": str(status),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    # Then: only public workflow-configured Pages succeeds; lookup failure is propagated.
    assert result.returncode == expected, result.stderr


def _exercise_build_step(
    tmp_path: Path, settings: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    workflow = _WORKFLOW.read_text(encoding="utf-8")
    assert "persist-credentials: false\n          fetch-depth: 0\n" in workflow
    step = workflow.split("      - name: Build and check the artifact\n", 1)[1]
    environment, _, script = step.partition("        run: |\n")
    body = script.split("      - uses:", 1)[0]
    assert "PUBLISH_DOCS: ${{ inputs.publish }}" in environment
    assert (
        "EARLIER_PUBLIC_SOURCE_REVISION: ${{ vars.EARLIER_PUBLIC_SOURCE_REVISION }}" in environment
    )
    for key in _RESULTS_ENV.keys() | _HW_LIMITS_ENV.keys():
        assert f"{key}: ${{{{ vars.{key} }}}}" in environment
    assert "MAINTAINER_ACKNOWLEDGEMENTS" not in workflow
    assert body.strip()
    (tmp_path / "runner temp").mkdir()
    stub = tmp_path / ".venv/bin/python"
    stub.parent.mkdir(parents=True)
    stub.write_text(_DOCS_STUB, encoding="utf-8")
    stub.chmod(0o755)
    (tmp_path / "hw-limits-fixture.json").write_bytes(_HW_LIMITS_BYTES)
    return subprocess.run(
        ("bash", "-e", "-o", "pipefail", "-c", _BUILD_STUBS + body),
        cwd=tmp_path,
        env={
            "PUBLISH_DOCS": "false",
            "RUNNER_TEMP": str(tmp_path / "runner temp"),
            "GITHUB_REPOSITORY": "example/docs",
            "GITHUB_SHA": _SOURCE_REVISION,
            "TEST_CHECKED_OUT": _RESULTS_REVISION,
            **settings,
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )


@pytest.mark.parametrize(
    ("with_earlier", "with_hw_limits"),
    (
        pytest.param(False, False, id="one-commit-default"),
        pytest.param(True, True, id="earlier-source-and-hw-limits"),
    ),
)
def test_should_use_the_same_results_pin_when_building_and_checking_pages(
    tmp_path: Path, with_earlier: bool, with_hw_limits: bool
) -> None:
    # Given: complete publish settings, optionally adding earlier source pin and probe limits.
    settings = {**_RESULTS_ENV, "PUBLISH_DOCS": "true"}
    if with_earlier:
        settings["EARLIER_PUBLIC_SOURCE_REVISION"] = _EARLIER_SOURCE_REVISION
    if with_hw_limits:
        settings.update(_HW_LIMITS_ENV)
    # When: the workflow build body runs against offline command stand-ins.
    result = _exercise_build_step(tmp_path, settings)
    # Then: both invocations use the exact fetched checkout and all strict flags.
    assert result.returncode == 0, result.stderr
    root = (tmp_path / "git-root").read_text(encoding="utf-8")
    assert Path(root).parent == tmp_path / "runner temp"
    assert (tmp_path / "fetched-revision").read_text(encoding="utf-8") == _RESULTS_REVISION
    expected = ["-m", "kamerton_quality.docs_site", "--output", "build/docs-site-pages"]
    if with_earlier:
        expected.extend(("--earlier-public-source-revision", _EARLIER_SOURCE_REVISION))
    if with_hw_limits:
        (hw_limits,) = (tmp_path / "runner temp").glob(
            "results-hardware-limits.*/hardware-limits.json"
        )
        assert hw_limits.read_bytes() == _HW_LIMITS_BYTES
        expected.extend(("--results-hardware-limits", str(hw_limits)))
    expected.extend(
        (
            "--results-root",
            root,
            "--results-revision",
            _RESULTS_REVISION,
            "--public-source-revision",
            _SOURCE_REVISION,
            "--require-complete-results",
            "--require-release-metadata",
        )
    )
    for command in ("build", "check"):
        data = (tmp_path / f"docs-call-{command}").read_bytes().split(b"\0")
        assert [item.decode() for item in data] == [*expected, command, ""]
    assert (tmp_path / "runner temp/artifact.tar").is_file()


@pytest.mark.parametrize(
    ("extra", "expected"),
    (
        pytest.param({"PUBLISH_DOCS": "true"}, "require RESULTS_REPOSITORY", id="no-pin"),
        pytest.param(
            {"RESULTS_REVISION": _RESULTS_REVISION}, "require RESULTS_REPOSITORY", id="no-repo"
        ),
        pytest.param(
            {"RESULTS_REPOSITORY": _RESULTS_ENV["RESULTS_REPOSITORY"]},
            "require RESULTS_REPOSITORY",
            id="no-revision",
        ),
        pytest.param(
            {**_RESULTS_ENV, "RESULTS_REPOSITORY": "anyone/results"},
            "must be kernadium/kamerton-results",
            id="wrong-repo",
        ),
        pytest.param(
            {**_RESULTS_ENV, "RESULTS_REVISION": "main"}, "full lowercase", id="branch-pin"
        ),
        pytest.param({**_RESULTS_ENV, "GITHUB_SHA": "a" * 39}, "full lowercase", id="short-source"),
        pytest.param(
            {**_RESULTS_ENV, "TEST_CHECKED_OUT": _SOURCE_REVISION},
            "does not match RESULTS_REVISION",
            id="wrong-checkout",
        ),
        pytest.param(
            {"EARLIER_PUBLIC_SOURCE_REVISION": _EARLIER_SOURCE_REVISION},
            "require RESULTS_REPOSITORY",
            id="earlier-without-results",
        ),
        pytest.param(
            {**_RESULTS_ENV, "EARLIER_PUBLIC_SOURCE_REVISION": "c" * 39},
            "EARLIER_PUBLIC_SOURCE_REVISION must be a full lowercase",
            id="short-earlier-source",
        ),
        pytest.param(
            {**_RESULTS_ENV, "EARLIER_PUBLIC_SOURCE_REVISION": _SOURCE_REVISION},
            "strict ancestor of GITHUB_SHA",
            id="earlier-equals-source",
        ),
        pytest.param(
            {"RESULTS_HARDWARE_LIMITS_TAG": "v1.0"},
            "require RESULTS_REPOSITORY",
            id="hw-limits-without-results",
        ),
        pytest.param(
            {**_RESULTS_ENV, "RESULTS_HARDWARE_LIMITS_TAG": "v1.0"},
            "Results hardware limits require a release tag",
            id="partial-hw-limits",
        ),
        pytest.param(
            {**_RESULTS_ENV, **_HW_LIMITS_ENV, "RESULTS_HARDWARE_LIMITS_ASSET": "*.json"},
            "a plain asset name",
            id="hw-limits-glob",
        ),
        pytest.param(
            {**_RESULTS_ENV, **_HW_LIMITS_ENV, "RESULTS_HARDWARE_LIMITS_TAG": "--repo"},
            "Results hardware limits require a release tag",
            id="option-hw-limits-tag",
        ),
        pytest.param(
            {**_RESULTS_ENV, **_HW_LIMITS_ENV, "RESULTS_HARDWARE_LIMITS_SHA256": "a" * 64},
            "Results hardware limits SHA-256 mismatch",
            id="wrong-hw-limits-bytes",
        ),
    ),
)
def test_should_refuse_publication_when_pages_results_are_incomplete_or_unverified(
    tmp_path: Path, extra: dict[str, str], expected: str
) -> None:
    # Given: an incomplete or unverified workflow input set.
    # When: the actual build body runs against offline command stand-ins.
    result = _exercise_build_step(tmp_path, extra)
    # Then: failure precedes both docs invocations and artifact creation.
    assert result.returncode == 1
    assert expected in result.stderr
    assert not list(tmp_path.glob("docs-call-*"))
    assert not (tmp_path / "runner temp/artifact.tar").exists()


def test_should_allow_unpinned_preview_when_publication_is_disabled(tmp_path: Path) -> None:
    # Given: a preview that did not opt into publication and supplied no results settings.
    # When: the build body runs.
    result = _exercise_build_step(tmp_path, {})
    # Then: preview still builds and checks without fetching results.
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "git-root").exists()
    for command in ("build", "check"):
        assert b"--results-" not in (tmp_path / f"docs-call-{command}").read_bytes()
