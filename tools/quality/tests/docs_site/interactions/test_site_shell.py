"""The site shell's build pieces: bundling, inlined data, facts, vocabulary and typed numbers."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from kamerton_quality.cli import main as quality_main
from kamerton_quality.coverage_execution.coverage_environment_hosts import (
    selected_test_executable,
)
from kamerton_quality.docs_site import output as site_output
from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.bundle import BundleError, bundle, data_script
from kamerton_quality.docs_site.checks.readability import measure_guided_text
from kamerton_quality.docs_site.checks.readability_extract import load_readability_policy
from kamerton_quality.docs_site.digit_scan import hand_typed, scan_pages
from kamerton_quality.docs_site.facts.engine_catalog import load_engine_catalog
from kamerton_quality.docs_site.facts.fact_sets import fact_table
from kamerton_quality.docs_site.facts.tokens import FactError, expand, format_fact
from kamerton_quality.docs_site.fragments import check_vocabulary
from kamerton_quality.docs_site.highlight import quote_lines
from kamerton_quality.docs_site.navigation import Place, check_table, table_of_contents
from kamerton_quality.docs_site.node_runtime import lint_scripts, node_executable
from kamerton_quality.docs_site.node_tools import DocumentationToolError
from kamerton_quality.docs_site.pages import current_engines
from kamerton_smoke import process as smoke_process

from tools.quality.tests.docs_site.code_examples_fixture import stage_docs_test_tools

_ROOT = Path(__file__).resolve().parents[5]
_CONTENT = _ROOT / "tools/docs-site/content"
# Pages whose numbers are not all generated yet; each still carries typed numbers, and a page
# leaves this list as soon as it is clean (the test below fails while a listed page is clean).
_NOT_YET_GENERATED = frozenset(
    {
        "decisions.md",
        "findings.md",
        "format-comparison.html",
        "install.md",
        "learning.md",
        "limitations.md",
        "measuring-speed.md",
        "neuron-reset.md",
        "number-formats.html",
        "numerics.md",
        "random-numbers.html",
        "results.md",
        "rounding.html",
        "starting-weights.html",
        "verification.md",
    }
)

_TWO_MODULES = {
    "a.mjs": "import {double} from './b.mjs';\nexport function run() { return double(2); }\n",
    "b.mjs": "export const double = (value) => value * 2;\n",
}
_PUBLISH_RUN = 'window.KAMERTON.run = __import("a.mjs").run;'
# Runs a classic script the way a page does, with only a window object, and prints run().
_RUN_IN_PAGE = (
    "const vm = require('node:vm'); const window = {KAMERTON: {}};"
    "vm.runInNewContext(require('node:fs').readFileSync(0, 'utf8'), {window});"
    "process.stdout.write(String(window.KAMERTON.run()));"
)


def test_should_write_one_classic_script_when_modules_import_each_other() -> None:
    # Given: two ES modules, one importing the other.
    sources = _TWO_MODULES
    # When: they are bundled with a tail that publishes the entry's export.
    script = bundle(sources, ("a.mjs",), _PUBLISH_RUN)
    # Then: one classic function holds both modules, wired by the registry, and runs as written.
    lines = script.splitlines()
    assert (lines[0], lines[1], lines[-1]) == ("(function () {", '"use strict";', "})();")
    assert lines[-2] == _PUBLISH_RUN
    entry = lines.index('__define("a.mjs", function (__exports) {')
    assert lines[entry + 1 : entry + 5] == [
        'const { double } = __import("b.mjs");',
        "function run() { return double(2); }",
        "",
        '__exports["run"] = run;',
    ]
    dependency = lines.index('__define("b.mjs", function (__exports) {')
    assert dependency > entry and lines[dependency + 3] == '__exports["double"] = double;'
    result = subprocess.run(
        (node_executable(_ROOT), "-e", _RUN_IN_PAGE),
        input=script,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert result.stdout == "4"


def test_should_run_bundled_script_with_staged_node_when_path_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a work folder with git and node staged via stage-test-tools and an empty PATH.
    git_host = Path(selected_test_executable(_ROOT, "git")).resolve(strict=True)
    node_host = Path(selected_test_executable(_ROOT, "node")).resolve(strict=True)
    runner_bin = tmp_path / "runner-bin"
    runner_bin.mkdir()
    (runner_bin / "git").symlink_to(git_host)
    (runner_bin / "node").symlink_to(node_host)
    monkeypatch.setenv("PATH", str(runner_bin))
    assert quality_main(["stage-test-tools", "--repository-root", str(tmp_path)]) == 0
    assert smoke_process.staged_executable(tmp_path, "git") == git_host
    assert smoke_process.staged_executable(tmp_path, "node") == node_host
    monkeypatch.setenv("PATH", "")
    script = bundle(_TWO_MODULES, ("a.mjs",), _PUBLISH_RUN)
    # When: node_executable resolves Node for that work folder and runs the bundled script.
    resolved = node_executable(tmp_path)
    result = subprocess.run(
        (resolved, "-e", _RUN_IN_PAGE),
        input=script,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    # Then: the exact staged executable runs cleanly with PATH still empty.
    assert Path(resolved) == node_host
    assert result.stdout == "4"


@pytest.mark.parametrize(
    ("defect", "expected_reason"),
    [
        pytest.param(
            "missing-locator",
            "staged test tools locator is not a regular file",
            id="missing-locator",
        ),
        pytest.param("without-node", "staged node locator is absent", id="without-node"),
        pytest.param(
            "relative-node",
            "staged test tools host is not a resolved executable",
            id="relative-node",
        ),
        pytest.param(
            "symlink-node", "staged test tools host is not a resolved executable", id="symlink-node"
        ),
    ],
)
def test_should_refuse_node_lookup_when_path_is_closed_and_staged_node_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str, expected_reason: str
) -> None:
    # Given: an empty PATH and an absent, incomplete or unsafe staged test-tools locator.
    git_host = Path(selected_test_executable(_ROOT, "git")).resolve(strict=True)
    node_host = Path(selected_test_executable(_ROOT, "node")).resolve(strict=True)
    if defect != "missing-locator":
        document: dict[str, object] = {
            "git_executable": git_host.as_posix(),
            "schema": "kamerton.coverage-test-tools/v1",
        }
        if defect == "relative-node":
            document["node_executable"] = "node"
        elif defect == "symlink-node":
            alias = tmp_path / "node-alias"
            alias.symlink_to(node_host)
            document["node_executable"] = alias.as_posix()
        receipt = tmp_path / "build/coverage/tmp/test-tools.json"
        receipt.parent.mkdir(parents=True)
        receipt.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setenv("PATH", "")
    # When: node_executable tries to locate Node for that work folder.
    # Then: lookup stops with DocumentationToolError surfacing the real staged-lookup cause.
    with pytest.raises(DocumentationToolError, match=expected_reason):
        node_executable(tmp_path)


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("const later = import('./b.mjs');\n", id="dynamic-import"),
        pytest.param("const here = import.meta.url;\n", id="import-meta"),
        pytest.param("import x from 'some-package';\n", id="bare-package"),
        pytest.param("  import {double} from './b.mjs';\n", id="indented-import"),
    ],
)
def test_should_refuse_a_module_form_when_the_bundler_cannot_translate_it(source: str) -> None:
    # Given: one module with a form a classic script cannot express.
    sources = {"a.mjs": source, "b.mjs": _TWO_MODULES["b.mjs"]}
    # When: it is bundled.
    refusal = pytest.raises(BundleError, match=r"a\.mjs")
    # Then: bundling stops with the module and line instead of guessing.
    with refusal:
        bundle(sources, ("a.mjs",), "")


@pytest.mark.parametrize(
    ("sources", "pattern"),
    [
        pytest.param(
            {"a.mjs": "import {triple} from './b.mjs';\n", "b.mjs": _TWO_MODULES["b.mjs"]},
            "does not export triple",
            id="unexported-name",
        ),
        pytest.param(
            {"a.mjs": "export const first = 1, second = 2;\n"},
            "declares several names",
            id="several-declarators",
        ),
        pytest.param(
            {
                "a.mjs": "import {back} from './b.mjs';\nexport const forth = 1;\n",
                "b.mjs": "import {forth} from './a.mjs';\nexport const back = 2;\n",
            },
            r"import cycle: a\.mjs -> b\.mjs -> a\.mjs",
            id="import-cycle",
        ),
    ],
)
def test_should_refuse_modules_when_their_links_cannot_be_trusted(
    sources: dict[str, str], pattern: str
) -> None:
    # Given: modules with a missing export, a multi-name export or an import cycle.
    entries = ("a.mjs",)
    # When: they are bundled.
    refusal = pytest.raises(BundleError, match=pattern)
    # Then: bundling stops and names the problem.
    with refusal:
        bundle(sources, entries, "")


def test_should_accept_default_parameters_when_one_export_declares_a_function() -> None:
    # Given: an exported arrow function whose parameters carry defaults (commas inside brackets).
    sources = {"a.mjs": "export const pad = (text, width = 2, fill = ' ') => text;\n"}
    # When: it is bundled.
    script = bundle(sources, ("a.mjs",), "")
    # Then: it is one declarator, not several, and is exported once.
    assert '__exports["pad"] = pad;' in script


def test_should_refuse_a_bundle_when_it_would_fetch_at_run_time() -> None:
    # Given: a module that loads data over the network.
    sources = {"a.mjs": "export async function load() { return fetch('x'); }\n"}
    # When: it is bundled.
    refusal = pytest.raises(BundleError, match="fetch")
    # Then: the bundle is refused, because pages opened from disk cannot fetch.
    with refusal:
        bundle(sources, ("a.mjs",), "")


def test_should_register_data_by_name_when_a_data_script_is_written() -> None:
    # Given: a small document with a closing script tag in its text.
    document = [{"title": "</script>"}]
    # When: it becomes a data script.
    script = data_script("search", document)
    # Then: it is one classic statement, with a closing tag that cannot end an HTML script.
    assert script == 'window.KAMERTON.data["search"] = [{"title":"<\\/script>"}];\n'


@pytest.mark.parametrize(
    ("key", "form", "expected"),
    [
        pytest.param("story.train.run.fp32.loss", "f3", "1.710", id="loss"),
        pytest.param(
            "story.forward.fp32.output.0.1", "f7", "\N{MINUS SIGN}1.0876479", id="negative-output"
        ),
        pytest.param(
            "story.optimizers.adamw32.optimizer_epsilon", "pow10", "10⁻⁸", id="power-of-ten"
        ),
        pytest.param("story.model.rms_epsilon", "tex_pow10", "10^{-6}", id="formula-power"),
        pytest.param("kp.engine_count", "count_word", "thirteen", id="count-in-words"),
        pytest.param("story.train.story.rating_out_of_10.1", "raw", "9", id="dotted-key"),
    ],
)
def test_should_format_a_generated_fact_when_a_page_names_it(
    key: str, form: str, expected: str
) -> None:
    # Given: the live fact table.
    table = fact_table(_ROOT, load_engine_catalog(_ROOT, current_engines(_ROOT)))
    # When: a fact is formatted the way a page asks for it.
    text = format_fact(table, key, form)
    # Then: the text matches the reference implementation's recorded value, digit for digit.
    assert text == expected


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("{{fact:kp.no_such_fact}}", id="unknown-fact"),
        pytest.param("{{fact:kp.engine_count|no_such_form}}", id="unknown-format"),
        pytest.param("{{other}}", id="other-syntax"),
    ],
)
def test_should_stop_the_build_when_a_token_cannot_be_resolved(text: str) -> None:
    # Given: a page token that names no fact, an unknown form, or another syntax.
    table: dict[str, object] = {"kp": {"engine_count": 3}}
    # When: the page is expanded.
    refusal = pytest.raises(FactError)
    # Then: expansion stops instead of printing a blank or the braces.
    with refusal:
        expand(text, table, where="test")


@pytest.mark.parametrize(
    "fragment",
    [
        pytest.param("<p>ok</p><script>alert(1)</script>", id="script"),
        pytest.param('<p onclick="go()">x</p>', id="event-handler"),
        pytest.param('<a href="javascript:go()">x</a>', id="script-link"),
        pytest.param("<iframe src='x'></iframe>", id="frame"),
    ],
)
def test_should_refuse_markup_when_it_is_outside_the_page_vocabulary(fragment: str) -> None:
    # Given: a page fragment with a script, a handler, a script link or a frame.
    name = "page.html"
    # When: its vocabulary is checked.
    refusal = pytest.raises(ValueError, match=r"vocabulary|link")
    # Then: the check refuses it.
    with refusal:
        check_vocabulary(name, fragment)


def test_should_refuse_the_table_of_contents_when_a_page_has_no_place() -> None:
    # Given: the fixed table of contents with one engine page.
    table = table_of_contents((Place("engine-mojo", "Engines", "Mojo", "Mojo"),))
    slugs = {place.slug for place in table}
    # When: the built pages have an extra page, or lack one.
    extra, missing = slugs | {"stray"}, slugs - {"index"}
    # Then: both stop the build, naming the page.
    with pytest.raises(ValueError, match="unplaced stray"):
        check_table(table, extra)
    with pytest.raises(ValueError, match="not built index"):
        check_table(table, missing)


def test_should_refuse_a_quote_when_its_anchor_is_not_found_exactly_once(tmp_path: Path) -> None:
    # Given: a file whose anchor line appears twice, and an anchor that is missing.
    (tmp_path / "code.py").write_text("def a():\n    pass\ndef a():\n    pass\n", encoding="utf-8")
    (tmp_path / "one.py").write_text("x = 1\ndef a():\n    pass\n", encoding="utf-8")
    # When: each is quoted.
    unique = quote_lines(tmp_path, "one.py", "def a():", 2)
    # Then: the quote stops the build for the repeated and the missing anchor only.
    assert unique == ("def a():\n    pass", 2)
    with pytest.raises(ValueError, match="2 times"):
        quote_lines(tmp_path, "code.py", "def a():", 2)
    with pytest.raises(ValueError, match="0 times"):
        quote_lines(tmp_path, "code.py", "def b():", 1)


@pytest.mark.parametrize(
    ("planted", "found"),
    [
        pytest.param("<p>A training step moves 2.87 GB.</p>", True, id="typed-size"),
        pytest.param('<p><span class="tex">B = 32</span></p>', True, id="typed-in-formula"),
        pytest.param(
            "<p>{{fact:kp.engine_count}} engines in BF16 and FP32, GRAPH-001.</p>",
            False,
            id="token-and-names",
        ),
        pytest.param(
            '<p><span class="tex">\\mathrm{fl}_{32}(x)</span></p>', False, id="format-subscript"
        ),
    ],
)
def test_should_flag_a_typed_number_when_a_page_contains_one(planted: str, found: bool) -> None:
    # Given: page sources with and without a typed quantity (a positive and a negative control).
    source = '<!-- page: {"title": "t", "summary": "s"} -->\n' + planted
    # When: the scan reads them.
    hits = hand_typed(source)
    # Then: only the typed quantities are reported.
    assert bool(hits) is found


def test_should_find_no_typed_number_when_a_generated_page_is_scanned() -> None:
    # Given: every page source of the site.
    sources = [
        *sorted((_CONTENT / "pages").glob("*.html")),
        *sorted(_CONTENT.glob("*.md")),
        *sorted((_CONTENT / "include").glob("*.md")),
    ]
    # When: the scan looks for numbers that are not fact tokens.
    found = scan_pages(sources)
    # Then: only the pages still listed as not yet generated carry typed numbers, and each of
    # them still does, so a cleaned page must leave the list.
    assert set(found) == _NOT_YET_GENERATED


def test_should_load_only_classic_scripts_when_the_site_is_built() -> None:
    # Given: the live repository.
    root = _ROOT
    # When: the site is built.
    built = products(root)
    pages = {name: payload.decode() for name, payload in built.items() if name.endswith(".html")}
    scripts = [payload.decode() for name, payload in built.items() if name.endswith(".js")]
    # Then: no page uses a module script or an inline script, and no script fetches.
    assert pages and all('type="module"' not in page for page in pages.values())
    assert all("<script>" not in page for page in pages.values())
    assert all("fetch(" not in script for script in scripts)
    assert not any(name.endswith((".mjs", ".wasm")) for name in built)
    # Shell pages run first-paint before the stylesheet. The offline experiment runs no code.
    for name, page in pages.items():
        if name == "assets/photographic-memory/index.html":
            assert "<script" not in page and 'src="target.png"' in page
            continue
        head = page.split("</head>")[0]
        assert head.index('<script src="assets/init.') < head.index('rel="stylesheet"')


def test_should_show_one_plain_preview_notice_on_every_shell_page_when_built() -> None:
    # Given: the live repository and the notice every shell page carries.
    notice = (
        "<strong>Preview</strong> — results are preliminary, and interfaces may change. "
        '<a href="limitations.html">What this means</a>'
    )
    # When: the site is built.
    built = products(_ROOT)
    pages = {
        name: payload.decode()
        for name, payload in built.items()
        if name.endswith(".html") and "/" not in name
    }
    # Then: each shell page shows it once, its link resolves, and Guided readers can read it.
    assert pages and "limitations.html" in pages
    for name, page in pages.items():
        assert page.count('class="preview-banner"') == 1, name
        assert notice in page, name
    grade, _, _, _ = measure_guided_text(
        "Preview — results are preliminary, and interfaces may change. What this means"
    )
    assert grade <= load_readability_policy(_ROOT / "tools/docs-site").max_paragraph_fk_grade


def test_should_name_missing_extra_and_changed_files_when_the_site_does_not_reproduce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a written site that lacks one file, has one stray file and one changed line.
    written = tmp_path / "build/docs-site"
    written.mkdir(parents=True)
    (written / "same.html").write_bytes(b"one\n")
    (written / "page.html").write_bytes(b"<p>a</p>\n<p>old</p>\n")
    (written / "stray.txt").write_bytes(b"x")
    expected = {"same.html": b"one\n", "page.html": b"<p>a</p>\n<p>new</p>\n", "gone.js": b""}
    monkeypatch.setattr(site_output, "products", lambda *_, **__: expected)
    # When: the site is checked against what the inputs would build.
    with pytest.raises(ValueError) as refused:
        site_output.check_site(tmp_path, Path("build/docs-site"))
    # Then: the refusal names each kind of difference and the first differing line.
    message = str(refused.value)
    assert "missing gone.js" in message
    assert "extra stray.txt" in message
    assert (
        "first differing file page.html, line 2: expected '<p>new</p>', found '<p>old</p>'"
        in message
    )


def test_should_lint_docs_scripts_and_refuse_planted_defects_when_checked(tmp_path: Path) -> None:
    # Given: live docs scripts and temp repos with syntax, call, bundle, and empty-repo defects.
    checked = lint_scripts(_ROOT)
    (tmp_path / "syntax/tools/docs-site/assets").mkdir(parents=True)
    (tmp_path / "syntax/tools/docs-site/assets/code-switch.mjs").write_text(
        "export function broken( {\n", encoding="utf-8"
    )
    (tmp_path / "call/tools/docs-site/assets").mkdir(parents=True)
    (tmp_path / "call/tools/docs-site/assets/code-switch.mjs").write_text(
        'export function ok() { const url = "https://example.invalid"; debugger; return url; }\n',
        encoding="utf-8",
    )
    (tmp_path / "bundle/tools/docs-site/assets").mkdir(parents=True)
    (tmp_path / "bundle/tools/docs-site/assets/site.mjs").write_text(
        "import { missing } from './missing.mjs';\nexport const run = missing;\n", encoding="utf-8"
    )
    for name in ("syntax", "call", "bundle"):
        stage_docs_test_tools(tmp_path / name, _ROOT)
    (tmp_path / "empty").mkdir()
    # When: lint_scripts checks the live repo and each planted-defect repo.
    # Then: code-switch.mjs passes live while syntax, URL+call, missing import, and empty fail.
    assert _ROOT / "tools/docs-site/assets/code-switch.mjs" in checked
    with pytest.raises(ValueError, match=r"code-switch\.mjs: node --check failed"):
        lint_scripts(tmp_path / "syntax")
    with pytest.raises(ValueError, match=r"code-switch\.mjs:1: forbidden debugger"):
        lint_scripts(tmp_path / "call")
    with pytest.raises(BundleError, match=r"missing\.mjs"):
        lint_scripts(tmp_path / "bundle")
    with pytest.raises(ValueError, match="no documentation scripts found to lint"):
        lint_scripts(tmp_path / "empty")
