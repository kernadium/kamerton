"""Deterministic local artifacts; checked staging never replaces arbitrary directories."""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from string import Template

from .assets import StaticAssets, static_assets
from .bodies import page_body
from .checks import (
    check_glossary_readability,
    check_guided_readability,
    check_level_parity,
    check_rendered_guided_readability,
    check_rendered_number_parity,
)
from .code_switch import (
    code_catalog_data,
    code_switch_header,
    expand_code_examples,
    load_code_examples,
    validate_code_examples,
)
from .document import PageParts, Shell, page_document
from .facts.configurator_rules import load_configurator_rules
from .facts.engine_catalog import EngineCatalog, catalog_input_paths, load_engine_catalog
from .facts.engine_sections import engine_pages, engine_slug
from .facts.fact_sets import fact_input_paths, fact_table
from .facts.hardware_settings import load_hardware
from .facts.spec_views import spec_input_paths
from .fragments import fragment_pages
from .glossary import (
    Glossary,
    annotate_glossary_terms,
    glossary_page,
    glossary_search_records,
    load_glossary,
)
from .highlight import Renderer, quoted_input_paths, render_bodies
from .labs import declarations, lab_pages
from .narration.audio import NarrationAudioBundle, NarrationAudioConfig, verify_narration_audio
from .navigation import Place, check_table, table_of_contents
from .node_tools import LOCK_FOLDER, node_modules
from .pages import Page, content_pages, current_engines, source_identity
from .photo_assets import photo_assets
from .render import check_links, strip_level_directives
from .results import (
    PreviewResults,
    ResultsPin,
    ResultsRequirement,
    format_run_durations_markdown,
    format_run_durations_method_html,
    format_slow_engine_limitations_markdown,
    read_preview_results,
    results_input_paths,
)
from .results.run_durations import PINNED_GIT_RUN_DURATIONS_BASIS, resolve_run_duration_files
from .scripts import ScriptPlan, module_sources
from .shell import anchor_headings, hero_network, logo_file, strip_tags

MANIFEST = "build-manifest.json"
SCHEMA = "kamerton.docs-site-build/v2"
_RESULTS_SLUG = "results"
_METHOD_SLUG = "method"
_MEASURING_SPEED_SLUG = "measuring-speed"
_LIMITATIONS_SLUG = "limitations"
_RESULTS_SUMMARY = (
    "Preview numbers from the published run, with within-device places for complete unlabeled rows."
)


def _source_files(source: Path) -> tuple[Path, ...]:
    paths = tuple(
        path
        for folder in ("assets", "content", "data", "templates", "build-tools")
        for path in (source / folder).rglob("*")
    )
    if any(path.is_symlink() for path in paths):
        raise ValueError("documentation sources contain a symlink")
    return tuple(sorted(path for path in paths if path.is_file()))


def _input_paths(root: Path, results_pin: ResultsPin | None) -> tuple[Path, ...]:
    return tuple(
        sorted(
            {
                root / "LICENSE",
                root / "NOTICE",
                root / "spec/engines.json",
                root / LOCK_FOLDER / "package.json",
                root / LOCK_FOLDER / "package-lock.json",
                *spec_input_paths(root),
                *catalog_input_paths(root),
                *fact_input_paths(root),
                *quoted_input_paths(root),
                *(results_input_paths(root) if results_pin is not None else ()),
                *_source_files(root / "tools/docs-site"),
                *sorted((root / "spec").glob("*-package-layout.json")),
            }
        )
    )


def _with_results(page: Page, results: PreviewResults | None) -> Page:
    if results is None:
        return page
    if page.slug == _RESULTS_SLUG:
        return Page(page.slug, page.title, page.section, _RESULTS_SUMMARY, results.markdown())
    run_times_notice = (
        results.run_times_measured_on_version_notice or results.measured_on_version_notice
    )
    if page.slug == _METHOD_SLUG and results.run_durations is not None:
        return replace(
            page,
            fragment=page.fragment
            + format_run_durations_method_html(
                results.run_durations,
                measured_on_notice=run_times_notice,
            ),
        )
    if page.slug == _MEASURING_SPEED_SLUG and results.run_durations is not None:
        appended = (
            page.markdown.rstrip()
            + "\n\n"
            + format_run_durations_markdown(
                results.run_durations,
                measured_on_notice=run_times_notice,
            )
            + "\n"
        )
        return replace(page, markdown=appended)
    if page.slug == _LIMITATIONS_SLUG and results.slow_engine_limitations:
        appended = (
            page.markdown.rstrip()
            + "\n\n"
            + format_slow_engine_limitations_markdown(
                results.slow_engine_limitations,
                pytorch_scope_paragraph=results.pytorch_limitations_paragraph,
            )
            + "\n"
        )
        return replace(page, markdown=appended)
    return page


def _pages(
    source: Path, catalog: EngineCatalog, glossary: Glossary, results: PreviewResults | None
) -> tuple[Page, ...]:
    loaded = content_pages(source / "content")
    if results is not None and _RESULTS_SLUG not in {page.slug for page in loaded}:
        raise ValueError("documentation has no results page to fill")
    pages = (
        *(_with_results(page, results) for page in loaded),
        *(_with_results(page, results) for page in fragment_pages(source / "content/pages")),
        glossary_page(glossary),
        *engine_pages(catalog),
        *lab_pages(),
    )
    if len({page.slug for page in pages}) != len(pages) or "index" not in {
        page.slug for page in pages
    }:
        raise ValueError("documentation has repeated routes or no landing page")
    return pages


def _engine_places(catalog: EngineCatalog) -> tuple[Place, ...]:
    return tuple(
        Place(engine_slug(profile.identity), "Engines", profile.display_name, profile.family)
        for profile in catalog.engines
    )


def _search(
    pages: tuple[Page, ...], bodies: Mapping[str, str], glossary: Glossary
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = [
        {
            "title": page.title,
            "url": page.slug + ".html",
            "section": page.section,
            "kind": "page",
            "summary": page.summary,
            "text": strip_level_directives(page.markdown)
            if page.markdown
            else strip_tags(bodies[page.slug]),
        }
        for page in pages
    ]
    records.extend(glossary_search_records(glossary))
    return records


@dataclass(frozen=True)
class _Site:
    facts: dict[str, object]
    pages: tuple[Page, ...]
    bodies: dict[str, str]
    contents: dict[str, tuple[tuple[int, str, str], ...]]
    table: tuple[Place, ...]


_TITLED_LINK = re.compile(r'<a href="([a-z0-9-]+)\.html(#[a-z0-9-]+)?" data-title>[^<]*</a>')


def _fill_titles(body: str, titles: Mapping[str, str], slug: str) -> str:
    """A ``data-title`` link shows its target page's own title, so the two never drift."""

    def fill(match: re.Match[str]) -> str:
        if match.group(1) not in titles:
            raise ValueError(f"{slug}: titled link to a page that does not exist: {match.group(1)}")
        anchor = match.group(2) or ""
        return f'<a href="{match.group(1)}.html{anchor}">{html.escape(titles[match.group(1)])}</a>'

    return _TITLED_LINK.sub(fill, body)


def _check_guided_sources(source: Path, pages: tuple[Page, ...]) -> None:
    html_pages = {page.slug: page.fragment for page in pages if page.fragment}
    markdown_pages = {page.slug: page.markdown for page in pages if page.markdown}
    include_dir = source / "content/include"
    if include_dir.is_dir():
        for path in sorted(include_dir.glob("*.md")):
            markdown_pages[f"include/{path.stem}"] = path.read_text(encoding="utf-8")
    check_guided_readability(html_pages, markdown_pages, source)


def _site(
    root: Path, modules: Path, results: PreviewResults | None
) -> tuple[_Site, EngineCatalog, Glossary]:
    source = root / "tools/docs-site"
    catalog = load_engine_catalog(root, current_engines(root))
    glossary = load_glossary(root)
    facts = fact_table(root, catalog)
    pages = _pages(source, catalog, glossary, results)
    table = table_of_contents(_engine_places(catalog))
    check_table(table, (page.slug for page in pages))
    check_level_parity(pages, source)
    check_glossary_readability(glossary, source)
    _check_guided_sources(source, pages)
    by_slug = {page.slug: page for page in pages}
    ordered = tuple(by_slug[place.slug] for place in table)
    hero = hero_network()
    titles = {page.slug: page.title for page in ordered}
    examples = load_code_examples(root)
    validate_code_examples(
        root,
        examples,
        (profile.identity for profile in catalog.engines),
        strict_engines=True,
        engine_roots={profile.identity: profile.code_root for profile in catalog.engines},
    )
    raw = {
        page.slug: expand_code_examples(
            _fill_titles(page_body(page, source, facts, glossary, hero), titles, page.slug),
            catalog,
            examples,
            page.slug,
        )
        for page in ordered
    }
    rendered = render_bodies(Renderer(root, modules), raw)
    check_rendered_guided_readability(rendered, source)
    check_rendered_number_parity(rendered, source)
    bodies: dict[str, str] = {}
    contents: dict[str, tuple[tuple[int, str, str], ...]] = {}
    for page in ordered:
        annotated = annotate_glossary_terms(
            rendered[page.slug], glossary, skip=page.slug == "glossary"
        )
        bodies[page.slug], contents[page.slug] = anchor_headings(annotated)
    return _Site(facts, ordered, bodies, contents, table), catalog, glossary


def _page_data(
    root: Path,
    site: _Site,
    catalog: EngineCatalog,
    glossary: Glossary,
    audio_bundle: NarrationAudioBundle | None,
) -> dict[str, object]:
    source = root / "tools/docs-site"
    explainer_dir = source / "data/explainer"
    return {
        "glossary": json.loads((source / "data/glossary.json").read_bytes()),
        "code-catalog": code_catalog_data(catalog),
        "search": _search(site.pages, site.bodies, glossary),
        "declarations.json": declarations(root, catalog),
        "reference-examples.json": json.loads(
            (source / "data/reference-examples.json").read_bytes()
        ),
        "nn": site.facts["story"],
        "configurator-rules.json": load_configurator_rules(source),
        "hardware.json": load_hardware(root),
        "explainer-trace": json.loads((explainer_dir / "trace.json").read_bytes()),
        "explainer-storyboard": json.loads((explainer_dir / "storyboard.json").read_bytes()),
        "explainer-narration": json.loads((explainer_dir / "narration.json").read_bytes()),
        "explainer-glossary": json.loads((explainer_dir / "glossary.json").read_bytes()),
        "explainer-audio-manifest": None if audio_bundle is None else audio_bundle.manifest,
    }


def products(
    root: Path,
    results_pin: ResultsPin | None = None,
    *,
    photo_engine_root: Path | None = None,
    results_requirement: ResultsRequirement = "partial",
    narration_audio: NarrationAudioConfig | None = None,
) -> dict[str, bytes]:
    """Every generated file, using only validated results from a pinned local Git revision."""
    audio = NarrationAudioConfig() if narration_audio is None else narration_audio
    if audio.required and audio.root is None:
        raise ValueError("--require-narration-audio requires --narration-audio-root")
    source = root / "tools/docs-site"
    before = source_identity(root, _input_paths(root, results_pin))
    builder_before = _builder_identity()
    hw_limits_before = _hardware_limits_digest(results_pin)
    results = read_preview_results(root, results_pin, requirement=results_requirement)
    run_durations_before = _run_durations_digests(
        results_pin, results, json_only=results_requirement == "release"
    )
    modules = node_modules(root)
    site, catalog, glossary = _site(root, modules, None if results_pin is None else results)
    static = static_assets(source, modules, logo_file())
    audio_bundle = None if audio.root is None else verify_narration_audio(audio.root, source)
    data = _page_data(root, site, catalog, glossary, audio_bundle)
    plan = ScriptPlan(module_sources(source), data, static.d3_script, static.anime_script)
    documents = _render_documents(source, site, catalog, static, plan)
    result: dict[str, bytes] = {name: document.encode() for name, document in documents.items()}
    result.update(static.files)
    if audio_bundle is not None:
        result.update(audio_bundle.files)
    result.update(photo_assets(source, photo_engine_root, stylesheet=static.stylesheet))
    result.update(plan.files)
    result.update({name: (root / name).read_bytes() for name in ("LICENSE", "NOTICE")})
    check_links(documents, set(result))
    result["results.json"] = _json(results.record())
    hw_limits_after = _hardware_limits_digest(results_pin)
    run_durations_after = _run_durations_digests(
        results_pin, results, json_only=results_requirement == "release"
    )
    if (
        before != source_identity(root, _input_paths(root, results_pin))
        or builder_before != _builder_identity()
        or hw_limits_before != hw_limits_after
        or run_durations_before != run_durations_after
    ):
        raise ValueError("documentation inputs changed during build")
    manifest = _build_manifest(
        before,
        builder_before,
        result,
        _ManifestMetadata(
            page_count=len(site.pages),
            engine_count=len(catalog.engines),
            results_revision=results.revision,
            public_source_revision=(
                None if results_pin is None else results_pin.public_source_revision
            ),
            earlier_public_source_revision=(
                None if results_pin is None else results_pin.earlier_public_source_revision
            ),
            hardware_device_id=None if results_pin is None else results_pin.hardware_device_id,
            hardware_limits_sha256=hw_limits_before,
            run_durations_sha256=run_durations_before,
            audio_bundle=audio_bundle,
        ),
    )
    result[MANIFEST] = _json(manifest)
    return result


@dataclass(frozen=True, slots=True)
class _ManifestMetadata:
    page_count: int
    engine_count: int
    results_revision: str | None
    public_source_revision: str | None
    earlier_public_source_revision: str | None
    hardware_device_id: str | None
    hardware_limits_sha256: str | None
    run_durations_sha256: dict[str, str] | None
    audio_bundle: NarrationAudioBundle | None


def _render_documents(
    source: Path,
    site: _Site,
    catalog: EngineCatalog,
    static: StaticAssets,
    plan: ScriptPlan,
) -> dict[str, str]:
    shell = Shell(
        Template((source / "templates/page.html").read_text(encoding="utf-8")),
        site.table,
        {page.slug: page.title for page in site.pages},
        static.stylesheet,
        static.init_script,
        plan.data_file("search"),
        code_switch_header(catalog),
    )
    return {
        page.slug + ".html": page_document(
            shell,
            site.pages,
            index,
            PageParts(
                site.bodies[page.slug],
                site.contents[page.slug],
                plan.page_scripts(site.bodies[page.slug]),
            ),
        )
        for index, page in enumerate(site.pages)
    }


def _build_manifest(
    inputs: dict[str, str],
    builder_sources: dict[str, str],
    outputs: Mapping[str, bytes],
    metadata: _ManifestMetadata,
) -> dict[str, object]:
    manifest: dict[str, object] = {
        "schema": SCHEMA,
        "inputs": inputs,
        "builder_sources": builder_sources,
        "page_count": metadata.page_count,
        "engine_count": metadata.engine_count,
        "external_requests_required": False,
        "publication_performed": False,
        # Every other file of this output and its digest: what may later be pruned as ours.
        "outputs": {name: hashlib.sha256(payload).hexdigest() for name, payload in outputs.items()},
    }
    if metadata.results_revision is not None:
        manifest["results_commit"] = metadata.results_revision
    if metadata.public_source_revision is not None:
        manifest["public_source_revision"] = metadata.public_source_revision
    if metadata.earlier_public_source_revision is not None:
        manifest["earlier_public_source_revision"] = metadata.earlier_public_source_revision
    if metadata.hardware_device_id is not None:
        manifest["results_hardware_device"] = metadata.hardware_device_id
    if metadata.hardware_limits_sha256 is not None:
        manifest["results_hardware_limits_sha256"] = metadata.hardware_limits_sha256
    if metadata.run_durations_sha256:
        manifest["results_run_durations_sha256"] = metadata.run_durations_sha256
    if metadata.audio_bundle is not None:
        manifest["narration_audio"] = metadata.audio_bundle.manifest_record()
    return manifest


def _regular_file_digest(path: Path, label: str) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular file")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hardware_limits_digest(results_pin: ResultsPin | None) -> str | None:
    if results_pin is None or results_pin.hardware_limits_path is None:
        return None
    return _regular_file_digest(results_pin.hardware_limits_path, "results hardware limits")


def _run_durations_digests(
    results_pin: ResultsPin | None, results: PreviewResults, *, json_only: bool = False
) -> dict[str, str] | None:
    if results_pin is None or results.run_durations is None:
        return None
    if (
        results.run_durations.source_basis == PINNED_GIT_RUN_DURATIONS_BASIS
        and not results_pin.run_durations_paths
    ):
        return None
    commits = tuple(
        dict.fromkeys(
            commit
            for commit in (
                results_pin.public_source_revision,
                *(row.reproduction.source_revision for row in results.rows),
            )
            if commit is not None
        )
    )
    files = resolve_run_duration_files(
        results_pin.checkout,
        run_durations_paths=results_pin.run_durations_paths,
        expected_source_commits=commits,
        json_only=json_only,
    )
    if not files:
        return None
    return {
        path.name: _regular_file_digest(path, f"results run duration receipt {path.name}")
        for path in files
    }


def _json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def _builder_identity() -> dict[str, str]:
    folder = Path(__file__).parent
    return {
        path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.rglob("*.py"))
    }
