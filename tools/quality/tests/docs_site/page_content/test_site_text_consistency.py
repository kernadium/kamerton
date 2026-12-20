"""Site-text consistency: FAQ wording, per-row defects, unknown labels, and American spelling."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import cast

from kamerton_benchmark.jsonio import JsonObject
from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.results.formatting import JAX_GPU_TRAINING_CACHE_NOTE
from kamerton_quality.docs_site.results.limitations import (
    NOT_YET_KNOWN,
    REVIEWED_ROUTE_TIME_NOTES,
    SlowEngineLimitation,
    format_slow_engine_limitations_markdown,
)
from kamerton_quality.docs_site.results.models import PreviewResults, ResultIdentity, ResultRow
from kamerton_quality.docs_site.results.reproduction import Reproduction, reproduction

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT

_BRITISH_SPELLING_PATTERN = re.compile(
    r"\b("
    r"licence|maths|organised|colour|colours|coloured|neighbour|neighbours|neighbouring|"
    r"initialisation|initialise|initialised|initialiser|behaviour|acknowledgement|quantised|"
    r"normalisation|normalise|normalised|normalises|unnormalised|labelled|"
    r"parametrisation|parallelise|optimiser|optimisation|modelled|materialisers|"
    r"materialisation|levelled|generalisation|cancelled|grey|greyscale|catalogue|centre"
    r")\b",
    re.IGNORECASE,
)
_NOT_YET_PATTERN = re.compile(r"\bnot\s+yet\b", re.IGNORECASE)
_ALL_CURATED_DEFECT_IDS = [
    "julia_reactant_gpu_xla_tuning_off_gfx1151",
    "mojo_cpu_unpacked_8byte_slots",
    "mojo_gpu_not_qualified_tf32_enabled",
]


class _VisibleHtmlScanner(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.visible_chunks: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._skip_depth += 1
        for name, value in attrs:
            if name in {"aria-label", "placeholder", "title", "alt"} and value:
                self.visible_chunks.append((f"attr:{name}", value))

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self.visible_chunks.append(("text", data))


def _row_with_all_defects(engine_id: str, target: str, route_name: str) -> JsonObject:
    return {
        "route": {
            "engine_id": engine_id,
            "backend_id": "test",
            "provider_id": "test",
            "plan_id": f"{engine_id}-{target.lower()}-forward-session",
            "name": route_name,
            "ranked": True,
            "target": target,
            "number_type": "bf16",
        },
        "run_context": {
            "format_version": 1,
            "command": {"status": "recorded", "template_id": "preview_forward_network2_batch1_v1"},
            "source_revision": {"status": "not_recorded", "value": None},
            "source_tree": {"status": "not_recorded", "value": None},
            "machine": {"status": "recorded", "class": "laptop", "power_mode": "performance"},
            "runtime": {"status": "not_applicable", "id": None, "version": None, "mode": None},
            "known_defects": {"status": "reviewed", "ids": list(_ALL_CURATED_DEFECT_IDS)},
        },
    }


def test_should_explain_preview_places_and_avoid_not_yet_when_faq_and_limitations_render() -> None:
    # Given: live faq.md and an unattributed slow-engine limitation row.
    faq_text = (ROOT / "tools/docs-site/content/faq.md").read_text(encoding="utf-8")
    entry = SlowEngineLimitation(
        route_id="dotnet-optimized",
        engine_id="dotnet_optimized",
        engine_name=".NET Optimized",
        device="CPU",
        where_time_goes=None,
        code_owner="unknown",
    )
    # When: formatting the limitations table markdown.
    table = format_slow_engine_limitations_markdown((entry,), include_pytorch_scope=False)
    # Then: FAQ explains preview places and limitations uses 'unknown' with zero 'not yet'.
    assert "Places on the results page are preview places." in faq_text
    assert "No qualified ranking is published:" in faq_text
    assert NOT_YET_KNOWN == "unknown"
    assert "| unknown | unknown |" in table
    assert "states that it is unknown." in table
    assert _NOT_YET_PATTERN.search(table) is None


def test_should_display_only_route_owned_defects_with_limitations_wording_when_reviewed() -> None:
    # Given: rows carrying all three run-level defects across affected and unaffected routes.
    cases = (
        (
            "julia",
            "GPU",
            "Julia Reactant",
            "julia-gpu",
            "tuning switched off on gfx1151",
            ("8-byte slots", "use_tf32"),
        ),
        (
            "mojo",
            "CPU",
            "Mojo MAX",
            "mojo-cpu",
            "Outside packed matrix-multiply operands",
            ("tuning switched off", "use_tf32"),
        ),
        (
            "mojo",
            "GPU",
            "Mojo MAX",
            "mojo-gpu",
            "Mojo on the GPU is not qualified",
            ("tuning switched off", "8-byte slots"),
        ),
        ("julia", "CPU", "Julia", "julia-cpu", None, ("tuning switched off", "8-byte slots")),
        ("rust_educational", "CPU", "Rust Educational", "rust-educational", None, ("use_tf32",)),
        ("cpp_hip", "GPU", "C++ HIP", "cpp-hip", None, ("tuning switched off", "8-byte slots")),
    )
    # When: rendering each row's reproduction cell.
    rendered = [
        (
            expected_phrase,
            forbidden_phrases,
            reproduction(
                _row_with_all_defects(engine_id, target, name),
                route=route,
                released_code=None,
            ),
        )
        for engine_id, target, name, route, expected_phrase, forbidden_phrases in cases
    ]
    # Then: each row shows only its own defect (in limitations wording) with no foreign defect text.
    for expected_phrase, forbidden_phrases, item in rendered:
        text = item.markdown()
        for foreign in forbidden_phrases:
            assert foreign not in text
        if expected_phrase is None:
            assert "No known defects reported" in text
            assert item.record()["known_defects"] == []
        else:
            assert expected_phrase in text
            assert len(cast(list[str], item.record()["known_defects"])) == 1


def test_should_contain_zero_british_spellings_or_not_yet_when_docs_site_builds() -> None:
    # Given: the complete built docs-site HTML output from live repository inputs.
    built = products(ROOT)
    html_pages = {
        path: payload.decode("utf-8") for path, payload in built.items() if path.endswith(".html")
    }
    british_hits: list[tuple[str, str, str]] = []
    not_yet_hits: list[tuple[str, str, str]] = []
    # When: scanning visible text and accessibility/placeholder attributes of every HTML page.
    for rel_path, markup in sorted(html_pages.items()):
        scanner = _VisibleHtmlScanner()
        scanner.feed(markup)
        for where, text in scanner.visible_chunks:
            british_hits.extend(
                (rel_path, where, match.group(0))
                for match in _BRITISH_SPELLING_PATTERN.finditer(text)
            )
            not_yet_hits.extend(
                (rel_path, where, match.group(0)) for match in _NOT_YET_PATTERN.finditer(text)
            )
    # Then: zero British spellings and zero 'not yet' appear while anchors and classes survive.
    assert len(html_pages) > 0
    assert british_hits == []
    assert not_yet_hits == []
    assert 'id="maths-symbols"' in html_pages["glossary.html"]
    assert 'class="maths-disclosure"' in html_pages["adamw.html"]


def _synthetic_jax_row(*, target: str, profile_id: str, status: str = "preview") -> ResultRow:
    is_training = profile_id == "network_2_batch16384_adamw32"
    return ResultRow(
        identity=ResultIdentity(
            "python_jax",
            "xla_rocm" if target == "GPU" else "xla_cpu",
            "jax_xla",
            target,
            "bf16",
            f"python-jax-{target.lower()}",
            profile_id,
        ),
        point="AdamW32 training, batch 16,384" if is_training else "Forward, batch 1",
        engine="Kamerton's Python JAX engine",
        device=target,
        number_type="bf16",
        status=status,
        display="1.88 s/step" if status == "preview" else "No result file",
        raw_path="results/sample.json" if status == "preview" else None,
        source_sha256="a" * 64 if status == "preview" else None,
        training_label=None,
        unranked_comparison=False,
        reproduction=Reproduction(f"python-jax-{target.lower()}"),
    )


def test_should_disclose_jax_gpu_training_cache_and_triton_ce_exp_when_pages_render() -> None:
    # Given: live limitations.md plus PreviewResults with vs without a measured JAX GPU train row
    # (ranked JAX training rows always carry training_label=None).
    limitations_text = (ROOT / "tools/docs-site/content/limitations.md").read_text(encoding="utf-8")
    jax_gpu_train = _synthetic_jax_row(target="GPU", profile_id="network_2_batch16384_adamw32")
    jax_cpu_train = _synthetic_jax_row(target="CPU", profile_id="network_2_batch16384_adamw32")
    jax_gpu_fwd = _synthetic_jax_row(
        target="GPU", profile_id="diagnostic_network_2_batch1_existing_2a_streams"
    )
    jax_gpu_missing = _synthetic_jax_row(
        target="GPU", profile_id="network_2_batch16384_adamw32", status="missing"
    )
    jax_gpu_unusable = _synthetic_jax_row(
        target="GPU", profile_id="network_2_batch16384_adamw32", status="ran_unusable"
    )
    rev = "a" * 40
    # When: rendering Results pages with the JAX GPU training row vs non-affected rows.
    with_jax_gpu = PreviewResults(revision=rev, rows=(jax_gpu_train,))
    without_jax_gpu = PreviewResults(
        revision=rev, rows=(jax_cpu_train, jax_gpu_fwd, jax_gpu_missing, jax_gpu_unusable)
    )
    # Then: Results discloses JAX GPU training cache once in both views only when measured;
    # Limitations discloses Triton cross-entropy exponential with no per-route Triton time note.
    assert jax_gpu_train.training_label is None
    assert with_jax_gpu.markdown().count(JAX_GPU_TRAINING_CACHE_NOTE) == 1
    assert with_jax_gpu.markdown(repository_front_page=True).count(JAX_GPU_TRAINING_CACHE_NOTE) == 1
    assert JAX_GPU_TRAINING_CACHE_NOTE not in without_jax_gpu.markdown()
    assert JAX_GPU_TRAINING_CACHE_NOTE not in without_jax_gpu.markdown(repository_front_page=True)
    assert (
        "**The Python Triton engine computes its own exponential in the cross-entropy loss.**"
        in limitations_text
    )
    assert "Neither runs this function." in limitations_text
    assert "python-triton-gpu" not in REVIEWED_ROUTE_TIME_NOTES
