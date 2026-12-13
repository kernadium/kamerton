"""Pure Markdown generators for single-source engine sections and per-engine pages."""

from __future__ import annotations

from ..pages import Page
from .engine_catalog import EngineCatalog, EngineProfile


def engine_slug(engine_id: str) -> str:
    """Return the local documentation HTML slug for an engine identity."""
    return "engine-" + engine_id.replace("_", "-")


def _engine_link(engine_id: str) -> str:
    return f"[`{engine_id}`]({engine_slug(engine_id)}.html)"


def _format_routes_cell(profile: EngineProfile) -> str:
    entries = []
    for route in profile.routes:
        provider = route.get("provider_id")
        detail = f"`{route['backend_id']}` ({route['device']})"
        if provider:
            detail += f" — `{provider}`"
        entries.append(detail)
    return "; ".join(entries)


def _render_family_summary(catalog: EngineCatalog) -> str:
    by_family: dict[str, list[EngineProfile]] = {}
    for profile in catalog.engines:
        by_family.setdefault(profile.family, []).append(profile)
    lines = [
        "| Language family | Engines | Registered pages | Devices |",
        "|---|---:|---|---|",
    ]
    for family in catalog.family_order:
        members = by_family.get(family)
        if not members:
            continue
        links = ", ".join(_engine_link(member.identity) for member in members)
        devices = sorted({route["device"] for member in members for route in member.routes})
        lines.append(f"| {family} | {len(members)} | {links} | {', '.join(devices)} |")
    return "\n".join(lines)


def _render_lineage_section(catalog: EngineCatalog) -> str:
    by_group: dict[str, list[EngineProfile]] = {}
    for profile in catalog.engines:
        by_group.setdefault(profile.lineage_group, []).append(profile)
    sections: list[str] = []
    for group in catalog.lineage_groups:
        members = by_group.get(group.identity)
        if not members:
            continue
        guided_items: list[str] = []
        expert_items: list[str] = []
        for member in members:
            parent_note = (
                f" (optimized/compiled companion to {_engine_link(member.derived_from)})"
                if member.derived_from is not None
                else ""
            )
            guided_items.append(
                f"- {_engine_link(member.identity)} ({member.family}){parent_note}: "
                f"{member.guided_summary}"
            )
            expert_items.append(
                f"- {_engine_link(member.identity)} (`{member.code_root}`, {member.family})"
                f"{parent_note}: {member.expert_summary}"
            )
        sections.append(
            "\n".join(
                [
                    f"### {group.title} ({len(members)})",
                    "",
                    ":::guided",
                    group.guided,
                    "",
                    *guided_items,
                    ":::",
                    "",
                    ":::expert",
                    group.expert,
                    "",
                    *expert_items,
                    ":::",
                ]
            )
        )
    return "\n\n".join(sections)


def _render_code_table(catalog: EngineCatalog) -> str:
    lines = [
        "| Engine | Family | Kind | Code root | README | Status | Declared routes |",
        "|---|---|---|---|---|---|---|",
    ]
    lines.extend(
        f"| {_engine_link(profile.identity)} | {profile.family} | {profile.build_kind} | "
        f"`{profile.code_root}` | `{profile.readme_path}` | `{profile.status}` | "
        f"{_format_routes_cell(profile)} |"
        for profile in catalog.engines
    )
    return "\n".join(lines)


def _render_benchmark_section(catalog: EngineCatalog) -> str:
    profile_lines = [
        "### Benchmark network profiles",
        "",
        "| Network | Blocks | Input / width / inner / output | Output bias | Parameters | "
        "Batch sizes | Training profiles |",
        "|---|---:|---|---|---:|---|---:|",
    ]
    for summary in catalog.network_profiles:
        dims = (
            f"{summary.input_width} / {summary.model_width} / "
            f"{summary.intermediate_width} / {summary.output_width}"
        )
        batches = ", ".join(str(size) for size in summary.batch_sizes)
        bias_text = "yes" if summary.output_bias else "no"
        profile_lines.append(
            f"| `{summary.network_id}` | {summary.block_count} | {dims} | {bias_text} | "
            f"{summary.parameter_count:,} | {batches} | {summary.training_profile_count} |"
        )
    plan_lines = [
        "",
        "### Registered forward-session timing plans",
        "",
        "| Engine | Plan ID | Backend / provider | Target / device | Mode | "
        "Saved-tuning roots | Plan file |",
        "|---|---|---|---|---|---|---|",
    ]
    for profile in catalog.engines:
        roots = (
            ", ".join(f"`{entry}`" for entry in profile.tuning_roots)
            if profile.tuning_roots
            else "none"
        )
        plan_lines.extend(
            f"| {_engine_link(profile.identity)} | `{plan.plan_id}` | "
            f"`{plan.backend_id}` / `{plan.provider_id}` | "
            f"`{plan.target_id}` / `{plan.device_id}` | "
            f"`{plan.compute_dtype}` / `{plan.storage_dtype}` | {roots} | `{plan.path}` |"
            for plan in profile.benchmark_plans
        )
    return "\n".join([*profile_lines, *plan_lines])


def _render_device_matrix(catalog: EngineCatalog) -> str:
    lines = [
        "| Engine | Family | CPU routes | GPU routes |",
        "|---|---|---|---|",
    ]
    for profile in catalog.engines:
        cpu = [f"`{route['backend_id']}`" for route in profile.routes if route["device"] == "CPU"]
        gpu = [f"`{route['backend_id']}`" for route in profile.routes if route["device"] == "GPU"]
        cpu_cell = ", ".join(dict.fromkeys(cpu)) if cpu else "none"
        gpu_cell = ", ".join(dict.fromkeys(gpu)) if gpu else "none"
        lines.append(
            f"| {_engine_link(profile.identity)} | {profile.family} | {cpu_cell} | {gpu_cell} |"
        )
    return "\n".join(lines)


def _render_route_map_table(catalog: EngineCatalog) -> str:
    groups_by_id = {group.identity: group.title for group in catalog.lineage_groups}
    lines = [
        "| Engine | Family | Lineage track | Backend | Device | Provider | Target | Device ID | "
        "Timing plans |",
        "|---|---|---|---|---|---|---|---|---:|",
    ]
    for profile in catalog.engines:
        lineage = groups_by_id[profile.lineage_group]
        for route in profile.routes:
            backend = route["backend_id"]
            provider = route.get("provider_id")
            device_id = route.get("device_id")
            plan_count = sum(
                1
                for plan in profile.benchmark_plans
                if plan.backend_id == backend
                and (not provider or plan.provider_id == provider)
                and (not device_id or plan.device_id == device_id)
            )
            lines.append(
                f"| {_engine_link(profile.identity)} | {profile.family} | {lineage} | "
                f"`{backend}` | {route['device']} | "
                f"{_optional_code_cell(route, 'provider_id')} | "
                f"{_optional_code_cell(route, 'target_id')} | "
                f"{_optional_code_cell(route, 'device_id')} | {plan_count} |"
            )
    return "\n".join(lines)


def engine_catalog_tokens(catalog: EngineCatalog) -> dict[str, str]:
    """Return every engine-derived placeholder for Markdown content pages."""
    active_families = {profile.family for profile in catalog.engines}
    forward_plans = sum(len(profile.benchmark_plans) for profile in catalog.engines)
    active_routes = sum(len(profile.routes) for profile in catalog.engines)
    declared_devices = [
        {route["device"] for route in profile.routes} for profile in catalog.engines
    ]
    return {
        "family_count": str(len(active_families)),
        "forward_plan_count": str(forward_plans),
        "declared_route_count": str(active_routes),
        "declared_routes_both": str(sum(devices == {"CPU", "GPU"} for devices in declared_devices)),
        "declared_routes_gpu_only": str(sum(devices == {"GPU"} for devices in declared_devices)),
        "declared_routes_cpu_only": str(sum(devices == {"CPU"} for devices in declared_devices)),
        "engine_family_summary": _render_family_summary(catalog),
        "engine_lineage_section": _render_lineage_section(catalog),
        "engine_code_table": _render_code_table(catalog),
        "engine_benchmark_section": _render_benchmark_section(catalog),
        "engine_device_matrix": _render_device_matrix(catalog),
        "engine_route_map_table": _render_route_map_table(catalog),
    }


def _optional_code_cell(route: dict[str, str], field: str) -> str:
    value = route.get(field)
    return f"`{value}`" if value else "—"


def _render_engine_routes_table(profile: EngineProfile) -> list[str]:
    lines = [
        "| Backend | Device | Provider | Target | Device ID | Identity scheme |",
        "|---|---|---|---|---|---|",
    ]
    lines.extend(
        f"| `{route['backend_id']}` | {route['device']} | "
        f"{_optional_code_cell(route, 'provider_id')} | "
        f"{_optional_code_cell(route, 'target_id')} | "
        f"{_optional_code_cell(route, 'device_id')} | "
        f"{_optional_code_cell(route, 'target_identity_scheme')} |"
        for route in profile.routes
    )
    return lines


def _render_engine_plans_table(profile: EngineProfile) -> str:
    if not profile.benchmark_plans:
        return (
            "No forward-session timing plan is registered for this engine in "
            "`benchmarks/benchmark-definition.json`."
        )
    lines = [
        "| Plan ID | Backend / provider | Configuration ID | Compute / storage | "
        "Roster | Plan file |",
        "|---|---|---|---|---|---|",
    ]
    lines.extend(
        f"| `{plan.plan_id}` | `{plan.backend_id}` / `{plan.provider_id}` | "
        f"`{plan.configuration_id}` | `{plan.compute_dtype}` / `{plan.storage_dtype}` | "
        f"`{plan.roster_id}` | `{plan.path}` |"
        for plan in profile.benchmark_plans
    )
    return "\n".join(lines)


def _render_engine_metadata_table(profile: EngineProfile, catalog: EngineCatalog) -> list[str]:
    groups_by_id = {group.identity: group for group in catalog.lineage_groups}
    group = groups_by_id[profile.lineage_group]
    companion = (
        _engine_link(profile.derived_from) if profile.derived_from is not None else "standalone"
    )
    optional_opt = (
        ", ".join(f"`{name}`" for name in profile.optional_optimizers)
        if profile.optional_optimizers
        else "none"
    )
    tuning_text = (
        ", ".join(f"`{root}`" for root in profile.tuning_roots)
        if profile.tuning_roots
        else "none declared in `benchmarks/tuning-choice-roots.json`"
    )
    return [
        "| Field | Value |",
        "|---|---|",
        f"| Engine identity | `{profile.identity}` |",
        f"| Language family | {profile.family} |",
        f"| Registry status | **{profile.status}** |",
        f"| Lineage track | {group.title} (`{group.identity}`) |",
        f"| Lineage companion | {companion} |",
        f"| Build kind | `{profile.build_kind}` |",
        f"| Engine directory | `{profile.code_root}` |",
        f"| Workspace component path | `{profile.component_path}` |",
        f"| Engine README | `{profile.readme_path}` |",
        f"| Optional optimizers | {optional_opt} |",
        f"| Saved-tuning roots | {tuning_text} |",
    ]


def render_engine_page(profile: EngineProfile, catalog: EngineCatalog) -> str:
    """Render one complete registry-derived Markdown page for an engine."""
    metadata_lines = _render_engine_metadata_table(profile, catalog)
    route_lines = _render_engine_routes_table(profile)
    plans_markdown = _render_engine_plans_table(profile)
    notes_markdown = "\n".join(f"- {note}" for note in profile.source_notes)
    return "\n".join(
        [
            f"# {profile.display_name} (`{profile.identity}`)",
            "",
            ":::guided",
            profile.guided_summary,
            ":::",
            "",
            ":::expert",
            profile.expert_summary,
            ":::",
            "",
            "## Code location and lineage",
            "",
            *metadata_lines,
            "",
            "## Declared execution routes",
            "",
            *route_lines,
            "",
            "## Benchmark plans",
            "",
            plans_markdown,
            "",
            "## Inspect, build and test",
            "",
            "```sh",
            f"./kamerton list --engine {profile.identity} --json",
            f"./kamerton doctor --engine {profile.identity}",
            f"./kamerton setup --engine {profile.identity}",
            f"./kamerton build --engine {profile.identity}",
            f"./kamerton test --engine {profile.identity}",
            "```",
            "",
            "`setup` is the only step that downloads packages. Builds and tests stay offline. "
            "Run `list` to see the exact native commands and tool versions.",
            "",
            "## Evidence and limitations",
            "",
            notes_markdown,
            "",
            "A passing build is not proof of GPU runs or math checks. This page claims no speed, "
            "memory score, or cross-chip support. See "
            "[current engines](engines.html), [verification](verification.html), "
            "[number formats](number-formats.html), [what is verified](limitations.html) and "
            "[benchmark results](results.html).",
            "",
        ]
    )


def engine_pages(catalog: EngineCatalog) -> tuple[Page, ...]:
    """Generate one registry-derived Page per active engine in the catalog."""
    pages: list[Page] = []
    for profile in catalog.engines:
        devices = ", ".join(sorted({route["device"] for route in profile.routes}))
        summary = (
            f"{profile.display_name} ({profile.family}, {devices}): "
            f"code in {profile.code_root}, registry status {profile.status}."
        )
        pages.append(
            Page(
                engine_slug(profile.identity),
                profile.identity,
                "Engines",
                summary,
                render_engine_page(profile, catalog),
            )
        )
    return tuple(pages)
