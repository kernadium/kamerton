"""Dynamic site-wide language and engine catalog for the header code switch."""

from __future__ import annotations

import html
import re

from ..facts.engine_catalog import EngineCatalog
from ..facts.engine_sections import engine_slug

_FAMILY_LANGUAGE: dict[str, tuple[str, str]] = {
    "Python": ("python", "Python"),
    ".NET": ("csharp", "C#"),
    "Rust": ("rust", "Rust"),
    "C++": ("cpp", "C++"),
    "Julia": ("julia", "Julia"),
    "Mojo": ("mojo", "Mojo"),
}
_PREFERRED_LANGUAGE_ORDER = ("python", "csharp", "rust", "cpp", "julia", "mojo")
_SHORT_MARKS: dict[str, str] = {
    "python": "Py",
    "csharp": "C#",
    "rust": "Rs",
    "cpp": "C++",
    "julia": "Jl",
    "mojo": "Mo",
}
_CODE_ICON = (
    '<svg class="icon i-code" viewBox="0 0 24 24" width="16" height="16" fill="none" '
    'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" '
    'aria-hidden="true"><path d="m8 7-5 5 5 5M16 7l5 5-5 5M14 4l-4 16"/></svg>'
)
_CHEVRON_ICON = (
    '<svg class="icon i-chev-down" viewBox="0 0 24 24" width="14" height="14" fill="none" '
    'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" '
    'aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>'
)


def language_for_family(family: str) -> tuple[str, str]:
    """Return ``(lang_id, display_label)`` for a registry language family."""
    if family in _FAMILY_LANGUAGE:
        return _FAMILY_LANGUAGE[family]
    slug = re.sub(r"[^a-z0-9]+", "-", family.lower()).strip("-") or "text"
    return slug, family


def _ordered_language_groups(
    catalog: EngineCatalog,
) -> list[dict[str, object]]:
    by_lang: dict[str, dict[str, object]] = {}
    for profile in catalog.engines:
        lang_id, lang_label = language_for_family(profile.family)
        group = by_lang.setdefault(
            lang_id,
            {
                "id": lang_id,
                "label": lang_label,
                "short": _SHORT_MARKS.get(lang_id, lang_label[:2]),
                "family": profile.family,
                "engines": [],
            },
        )
        engines = group["engines"]
        assert isinstance(engines, list)
        engines.append(
            {
                "id": profile.identity,
                "label": profile.display_name,
                "slug": engine_slug(profile.identity),
            }
        )
    rank = {lang_id: index for index, lang_id in enumerate(_PREFERRED_LANGUAGE_ORDER)}
    return sorted(
        by_lang.values(), key=lambda item: (rank.get(str(item["id"]), 99), str(item["id"]))
    )


def code_catalog_data(catalog: EngineCatalog) -> dict[str, object]:
    """Build the classic-script catalog describing every active language and engine."""
    languages = _ordered_language_groups(catalog)
    engines: dict[str, dict[str, str]] = {}
    for group in languages:
        lang_id = str(group["id"])
        lang_label = str(group["label"])
        group_engines = group["engines"]
        assert isinstance(group_engines, list)
        for item in group_engines:
            assert isinstance(item, dict)
            engine_id = str(item["id"])
            engines[engine_id] = {
                "id": engine_id,
                "label": str(item["label"]),
                "lang": lang_id,
                "lang_label": lang_label,
                "slug": str(item["slug"]),
            }
    first_lang = str(languages[0]["id"]) if languages else "python"
    first_engines = languages[0]["engines"] if languages else []
    assert isinstance(first_engines, list)
    first_engine = str(first_engines[0]["id"]) if first_engines else ""
    return {
        "schema": "kamerton.docs-code-catalog/v1",
        "default_lang": first_lang,
        "default_engine": first_engine,
        "languages": languages,
        "engines": engines,
    }


def code_switch_header(catalog: EngineCatalog) -> str:
    """Render the site-wide header language and engine switcher from the active catalog."""
    data = code_catalog_data(catalog)
    languages = data["languages"]
    assert isinstance(languages, list)
    default_lang = str(data["default_lang"])
    default_engine = str(data["default_engine"])
    first_group = languages[0] if languages else None
    first_engines = first_group["engines"] if isinstance(first_group, dict) else []
    assert isinstance(first_engines, list)
    first_label = (
        str(first_engines[0]["label"])
        if len(first_engines) > 1
        else str(first_group["label"])
        if isinstance(first_group, dict)
        else "Code"
    )
    first_short = str(first_group["short"]) if isinstance(first_group, dict) else "Code"
    lang_buttons: list[str] = []
    engine_buttons: list[str] = []
    for group in languages:
        assert isinstance(group, dict)
        lang_id = str(group["id"])
        lang_label = str(group["label"])
        group_engines = group["engines"]
        assert isinstance(group_engines, list)
        selected = "true" if lang_id == default_lang else "false"
        tabindex = "0" if lang_id == default_lang else "-1"
        count_badge = (
            f'<span class="cs-count">{len(group_engines)}</span>' if len(group_engines) > 1 else ""
        )
        lang_buttons.append(
            f'<button type="button" role="radio" data-code-lang-choice="{html.escape(lang_id)}" '
            f'aria-checked="{selected}" tabindex="{tabindex}">'
            f"<span>{html.escape(lang_label)}</span>{count_badge}</button>"
        )
        for item in group_engines:
            assert isinstance(item, dict)
            engine_id = str(item["id"])
            engine_label = str(item["label"])
            eng_selected = "true" if engine_id == default_engine else "false"
            eng_tabindex = "0" if engine_id == default_engine else "-1"
            hidden_attr = "" if lang_id == default_lang else " hidden"
            engine_buttons.append(
                f'<button type="button" role="radio" '
                f'data-code-engine-choice="{html.escape(engine_id)}" '
                f'data-engine-lang="{html.escape(lang_id)}" '
                f'aria-checked="{eng_selected}" tabindex="{eng_tabindex}"{hidden_attr}>'
                f"{html.escape(engine_label)}</button>"
            )
    return (
        '<div class="code-switch-menu" data-code-switch-menu>'
        '<button class="code-switch-btn" type="button" data-code-switch-toggle '
        'aria-expanded="false" aria-controls="code-switch-panel" '
        f'aria-label="Code language and engine: {html.escape(first_label, quote=True)}">'
        f"{_CODE_ICON}"
        f'<span class="cs-btn-full" data-code-switch-label>{html.escape(first_label)}</span>'
        f'<span class="cs-btn-short" data-code-switch-short>{html.escape(first_short)}</span>'
        f"{_CHEVRON_ICON}</button>"
        '<div class="code-switch-panel" id="code-switch-panel" data-code-switch-panel hidden>'
        '<p class="cs-heading">Code language</p>'
        f'<div class="cs-langs" role="radiogroup" aria-label="Preferred code language" '
        f"data-code-lang-group>{''.join(lang_buttons)}</div>"
        '<p class="cs-heading">Engine</p>'
        f'<div class="cs-engines" role="radiogroup" aria-label="Preferred engine" '
        f"data-code-engine-group>{''.join(engine_buttons)}</div>"
        '<p class="cs-foot">Remembered across pages and carried in shared links '
        "(<code>?lang=</code>, <code>?engine=</code>).</p>"
        "</div></div>"
    )
