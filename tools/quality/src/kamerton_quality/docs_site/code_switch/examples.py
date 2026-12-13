"""Multi-language and multi-engine code example groups quoted from the repository at build time."""

from __future__ import annotations

import html
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from ..facts.engine_catalog import EngineCatalog
from ..facts.engine_sections import engine_slug
from .catalog import code_catalog_data
from .ownership import (
    OwnershipSubject,
    UsageProof,
    check_excerpt_prohibited_text,
    check_symbol_exists,
    check_variant_ownership,
)

CODE_EXAMPLES_FILE = "tools/docs-site/data/code-examples.json"
_SCHEMA = "kamerton.docs-code-examples/v1"
_CONCEPT_COMMENT = re.compile(r"<!--\s*engine-code:([a-z0-9_]+)\s*-->")
_LEFTOVER_ENGINE_CODE = re.compile(
    r'<!--\s*engine-code(?:\b[^>]*)?-->|<div\b[^>]*class="[^"]*\bengine-code\b'
)
_TRAILING_INCOMPLETE = ("||", "&&", ",", "(", "[", "{", "=", "+", "-", "*", "/")
_LANG_LABELS: dict[str, str] = {
    "python": "Python",
    "csharp": "C#",
    "rust": "Rust",
    "cpp": "C++",
    "julia": "Julia",
    "mojo": "Mojo",
}
_CLOSEST_LANGUAGES: dict[str, tuple[str, ...]] = {
    "python": ("julia", "mojo", "csharp", "rust", "cpp"),
    "julia": ("python", "mojo", "rust", "cpp", "csharp"),
    "mojo": ("python", "cpp", "rust", "julia", "csharp"),
    "csharp": ("rust", "cpp", "python", "julia", "mojo"),
    "rust": ("cpp", "csharp", "mojo", "python", "julia"),
    "cpp": ("rust", "mojo", "csharp", "python", "julia"),
}


@dataclass(frozen=True)
class CodeVariant:
    """One quoted source excerpt belonging to a concept code-switch block."""

    lang: str
    engine: str | None
    engines: tuple[str, ...]
    file: str
    anchor: str
    count: int
    symbol: str
    note: str
    reference: bool = False
    verified_by: Mapping[str, tuple[UsageProof, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class CodeConcept:
    """A concept's set of language/engine code variants."""

    concept_id: str
    title: str
    summary: str
    variants: tuple[CodeVariant, ...]


def _require_str(record: Mapping[str, object], field_name: str, where: str) -> str:
    value = record.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: missing or empty string field {field_name!r}")
    return value


def _parse_verified_by(raw: object, where: str) -> dict[str, tuple[UsageProof, ...]]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: verified_by must be a JSON object")
    parsed: dict[str, tuple[UsageProof, ...]] = {}
    for engine_id, entries in raw.items():
        if not isinstance(engine_id, str) or not isinstance(entries, list) or not entries:
            raise ValueError(f"{where}: verified_by[{engine_id!r}] must be a non-empty list")
        proofs: list[UsageProof] = []
        for idx, item in enumerate(entries):
            if not isinstance(item, dict):
                raise ValueError(f"{where}: verified_by[{engine_id!r}][{idx}] must be an object")
            proofs.append(
                UsageProof(
                    file=_require_str(item, "file", f"{where}:verified_by"),
                    contains=_require_str(item, "contains", f"{where}:verified_by"),
                )
            )
        parsed[engine_id] = tuple(proofs)
    return parsed


def _parse_variant(raw: object, where: str) -> CodeVariant:
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: variant must be a JSON object")
    lang = _require_str(raw, "lang", where)
    if lang not in _LANG_LABELS:
        raise ValueError(f"{where}: unsupported code-switch language {lang!r}")
    raw_engine = raw.get("engine")
    if raw_engine is not None and (not isinstance(raw_engine, str) or not raw_engine):
        raise ValueError(f"{where}: engine must be a non-empty string or null")
    raw_engines = raw.get("engines")
    engines: list[str] = []
    if raw_engines is not None:
        if not isinstance(raw_engines, list) or not all(
            isinstance(item, str) and item for item in raw_engines
        ):
            raise ValueError(f"{where}: engines must be a list of engine ids")
        engines = list(raw_engines)
    elif raw_engine is not None:
        engines = [raw_engine]
    reference = raw.get("reference", False)
    if not isinstance(reference, bool):
        raise ValueError(f"{where}: reference must be a boolean")
    count = raw.get("count")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError(f"{where}: count must be a positive integer")
    return CodeVariant(
        lang=lang,
        engine=raw_engine,
        engines=tuple(engines),
        file=_require_str(raw, "file", where),
        anchor=_require_str(raw, "anchor", where),
        count=count,
        symbol=_require_str(raw, "symbol", where),
        note=_require_str(raw, "note", where),
        reference=reference,
        verified_by=_parse_verified_by(raw.get("verified_by"), where),
    )


def load_code_examples(root: Path) -> dict[str, CodeConcept]:
    """Load and validate ``code-examples.json`` fail-closed."""
    path = root / CODE_EXAMPLES_FILE
    document = json.loads(path.read_bytes())
    if not isinstance(document, dict) or document.get("schema") != _SCHEMA:
        raise ValueError(f"{CODE_EXAMPLES_FILE}: expected schema {_SCHEMA!r}")
    raw_concepts = document.get("concepts")
    if not isinstance(raw_concepts, dict) or not raw_concepts:
        raise ValueError(f"{CODE_EXAMPLES_FILE}: concepts map must be non-empty")
    concepts: dict[str, CodeConcept] = {}
    for concept_id, raw_concept in raw_concepts.items():
        if not isinstance(concept_id, str) or not isinstance(raw_concept, dict):
            raise ValueError(f"{CODE_EXAMPLES_FILE}: invalid concept entry {concept_id!r}")
        raw_variants = raw_concept.get("variants")
        if not isinstance(raw_variants, list) or not raw_variants:
            raise ValueError(f"{CODE_EXAMPLES_FILE}: concept {concept_id!r} has no variants")
        variants = tuple(
            _parse_variant(item, f"{CODE_EXAMPLES_FILE}:{concept_id}[{index}]")
            for index, item in enumerate(raw_variants)
        )
        concepts[concept_id] = CodeConcept(
            concept_id=concept_id,
            title=_require_str(raw_concept, "title", concept_id),
            summary=_require_str(raw_concept, "summary", concept_id),
            variants=variants,
        )
    return concepts


def _strip_comments_and_strings(lines: list[str], lang: str) -> str:
    joined = "\n".join(lines)
    if lang in {"python", "julia", "mojo"}:
        joined = re.sub(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'', '""', joined)
    cleaned: list[str] = []
    comment_prefix = "#" if lang in {"python", "julia", "mojo"} else "//"
    for raw in joined.splitlines():
        no_str = re.sub(r'"(?:\\.|[^"\\])*"', '""', raw)
        if comment_prefix in no_str:
            no_str = no_str.split(comment_prefix, 1)[0]
        cleaned.append(no_str)
    return "\n".join(cleaned)


def _variant_active(variant: CodeVariant, known_ids: set[str]) -> bool:
    if variant.reference:
        return True
    if variant.engine is not None:
        return variant.engine in known_ids
    return not variant.engines or any(identity in known_ids for identity in variant.engines)


def _check_known_engines(variant: CodeVariant, where: str, known_ids: set[str]) -> None:
    for engine_id in (variant.engine, *variant.engines, *variant.verified_by):
        if engine_id is not None and engine_id not in known_ids:
            raise ValueError(f"{where}: unknown engine id {engine_id!r}")


def _check_excerpt_complete(root: Path, variant: CodeVariant, where: str) -> None:
    source_path = root / variant.file
    if not source_path.is_file():
        raise ValueError(f"{where}: missing source file {variant.file!r}")
    lines = source_path.read_text(encoding="utf-8").splitlines()
    hits = [index for index, line in enumerate(lines) if variant.anchor in line]
    if len(hits) != 1:
        raise ValueError(f"{where}: anchor matched {len(hits)} line(s) in {variant.file}")
    start = hits[0]
    end = start + variant.count
    if end > len(lines):
        raise ValueError(f"{where}: count {variant.count} runs past end of {variant.file}")
    excerpt = lines[start:end]
    last_line = excerpt[-1].strip()
    if not last_line:
        raise ValueError(f"{where}: excerpt ends on a blank line")
    if any(last_line.endswith(token) for token in _TRAILING_INCOMPLETE):
        raise ValueError(f"{where}: excerpt ends mid-statement ({last_line!r})")
    stripped = _strip_comments_and_strings(excerpt, variant.lang)
    for opener, closer in (("(", ")"), ("[", "]"), ("{", "}")):
        if stripped.count(opener) != stripped.count(closer):
            raise ValueError(
                f"{where}: excerpt has unbalanced {opener}{closer} "
                f"({stripped.count(opener)} vs {stripped.count(closer)})"
            )
    check_excerpt_prohibited_text(excerpt, where)
    check_symbol_exists(lines, end, variant.lang, variant.symbol, where)


def validate_code_examples(
    root: Path,
    concepts: Mapping[str, CodeConcept],
    known_engines: Iterable[str],
    *,
    engine_roots: Mapping[str, str],
    strict_engines: bool = True,
) -> None:
    """Fail closed when excerpts are malformed, mislabelled, unowned, or name unknown engines."""
    if not engine_roots:
        raise ValueError("validate_code_examples requires a non-empty engine_roots mapping")
    known_ids = set(known_engines)
    roots = dict(engine_roots)
    for concept_id, concept in concepts.items():
        active_count = 0
        for index, variant in enumerate(concept.variants):
            where = f"{CODE_EXAMPLES_FILE}:{concept_id}[{index}]"
            if strict_engines:
                _check_known_engines(variant, where, known_ids)
            elif not _variant_active(variant, known_ids):
                continue
            active_count += 1
            _check_excerpt_complete(root, variant, where)
            checked_engines = (
                variant.engines
                if strict_engines
                else tuple(eid for eid in variant.engines if eid in known_ids)
            )
            checked_proofs = (
                variant.verified_by
                if strict_engines
                else {
                    eid: proofs for eid, proofs in variant.verified_by.items() if eid in known_ids
                }
            )
            check_variant_ownership(
                root,
                OwnershipSubject(
                    file=variant.file,
                    reference=variant.reference,
                    engine=variant.engine,
                    engines=checked_engines,
                    verified_by=checked_proofs,
                    where=where,
                ),
                roots,
            )
        if known_ids and active_count == 0:
            raise ValueError(
                f"{CODE_EXAMPLES_FILE}:{concept_id}: no active variant for registered engines"
            )


def example_input_paths(root: Path) -> tuple[Path, ...]:
    """Every repository source file quoted by or proving ``code-examples.json``."""
    concepts = load_code_examples(root)
    paths: set[Path] = set()
    for concept in concepts.values():
        for variant in concept.variants:
            paths.add(root / variant.file)
            for proofs in variant.verified_by.values():
                for proof in proofs:
                    paths.add(root / proof.file)
    return tuple(sorted(paths))


def _active_variants(concept: CodeConcept, catalog: EngineCatalog) -> list[CodeVariant]:
    active_ids = {profile.identity for profile in catalog.engines}
    return [variant for variant in concept.variants if _variant_active(variant, active_ids)]


def _variant_label(variant: CodeVariant, engine_names: Mapping[str, str]) -> str:
    lang_label = _LANG_LABELS[variant.lang]
    if variant.reference:
        return f"{lang_label} (reference)"
    if variant.engine is not None:
        return engine_names.get(variant.engine, variant.engine)
    return f"{lang_label} (shared)"


def _default_variant_index(
    variants: list[CodeVariant], default_lang: str, default_engine: str
) -> int:
    for index, variant in enumerate(variants):
        if default_engine and (
            variant.engine == default_engine or default_engine in variant.engines
        ):
            return index
    for index, variant in enumerate(variants):
        if variant.lang == default_lang and not variant.reference:
            return index
    for index, variant in enumerate(variants):
        if variant.lang == default_lang:
            return index
    for candidate_lang in _CLOSEST_LANGUAGES.get(default_lang, ()):
        for index, variant in enumerate(variants):
            if variant.lang == candidate_lang:
                return index
    return 0


def _render_concept(concept: CodeConcept, catalog: EngineCatalog) -> str:
    engine_names = {profile.identity: profile.display_name for profile in catalog.engines}
    active_ids = {profile.identity for profile in catalog.engines}
    variants = _active_variants(concept, catalog)
    if not variants:
        return ""
    catalog_info = code_catalog_data(catalog)
    default_index = _default_variant_index(
        variants,
        str(catalog_info["default_lang"]),
        str(catalog_info["default_engine"]),
    )
    panels: list[str] = []
    for index, variant in enumerate(variants):
        lang_label = _LANG_LABELS[variant.lang]
        label = _variant_label(variant, engine_names)
        matching_engines = [identity for identity in variant.engines if identity in active_ids]
        engine_attr = html.escape(variant.engine or "", quote=True)
        engines_attr = html.escape(",".join(matching_engines), quote=True)
        default_attr = ' data-default-panel="true"' if index == default_index else ""
        ref_attr = ' data-reference="true"' if variant.reference else ""
        panel_id = html.escape(f"cs-{concept.concept_id}-{index}", quote=True)
        engine_link = (
            f'<a class="cs-engine-link" href="{engine_slug(variant.engine)}.html">Engine page</a>'
            if variant.engine is not None
            else ""
        )
        panels.append(
            f'<section class="code-panel" id="{panel_id}" role="tabpanel" data-code-panel '
            f'data-lang="{html.escape(variant.lang, quote=True)}" '
            f'data-lang-label="{html.escape(lang_label, quote=True)}" '
            f'data-engine="{engine_attr}" '
            f'data-engine-label="{html.escape(label, quote=True)}" '
            f'data-engines="{engines_attr}"{ref_attr}{default_attr}>'
            f'<div class="cs-panel-head">'
            f'<span class="cs-panel-badge">{html.escape(label)}</span>'
            f'<span class="cs-panel-note">{html.escape(variant.note)}</span>'
            f"{engine_link}</div>"
            f'<figure class="codeblock" data-lang="{html.escape(variant.lang, quote=True)}" '
            f'data-file="{html.escape(variant.file, quote=True)}" '
            f'data-anchor="{html.escape(variant.anchor, quote=True)}" '
            f'data-count="{variant.count}">'
            f'<figcaption><span class="code-symbol">'
            f"{html.escape(variant.symbol)}</span></figcaption>"
            f"<pre><code></code></pre></figure></section>"
        )
    return (
        f'<div class="code-switch" data-code-switch '
        f'data-concept="{html.escape(concept.concept_id, quote=True)}">'
        f'<div class="cs-head">'
        f'<p class="cs-title">{html.escape(concept.title)}</p>'
        f'<p class="cs-summary">{html.escape(concept.summary)}</p>'
        f"</div>"
        f'<div class="cs-bar" data-cs-controls></div>'
        f'<p class="code-fallback" role="status" data-code-fallback hidden></p>'
        f"{''.join(panels)}</div>"
    )


def expand_code_examples(
    body: str,
    catalog: EngineCatalog,
    concepts: Mapping[str, CodeConcept],
    slug: str,
) -> str:
    """Replace ``engine-code`` markers and refuse leftover unexpanded placeholders."""

    def replace(match: re.Match[str]) -> str:
        concept_id = match.group(1)
        if concept_id not in concepts:
            raise ValueError(f"{slug}: unknown code-example concept {concept_id!r}")
        return _render_concept(concepts[concept_id], catalog)

    body = _CONCEPT_COMMENT.sub(replace, body)
    if _LEFTOVER_ENGINE_CODE.search(body):
        raise ValueError(f"{slug}: leftover unexpanded engine-code placeholder")
    return body
