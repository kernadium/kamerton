"""Registered forward-session routes with their plain-English names, and the benchmark networks."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_exact_fields,
    require_object,
    require_string,
)
from ..machine.measurement_fitness import named_route_key

NAMES_PATH = Path("benchmarks/route-names.json")
EXECUTION_MODE_CAPTION = (
    "Compiled rows first turn the whole step into one or more optimized programs, then run "
    "them. Eager rows run each library operation as the code reaches it. Unmarked rows fit "
    "neither description exactly; most run their own hand-written kernels."
)
# Recorded after the large-batch trial: one chosen profile per network.
LARGE_BATCH_PATH = Path("benchmarks/large-batch.json")
_LARGE_BATCH_SCHEMA = "kamerton.large-batch-choice/v1"
PLANS_DIRECTORY = Path("benchmarks/plans")
PROFILE_PATHS = (
    Path("benchmarks/profiles/network-1-batch1.json"),
    Path("benchmarks/profiles/network-2-batch1.json"),
)
if TYPE_CHECKING:
    from ..forward_session.workload_profile import WorkloadProfile

_NAMES_SCHEMA = "kamerton.route-names/v1"
_NAME_FIELDS_ORDERED = ("engine_id", "backend_id", "family", "name", "device")
_NAME_FIELDS = frozenset(_NAME_FIELDS_ORDERED)
_OPTIONAL_NAME_FIELDS = frozenset({"execution_mode"})
RUNTIME_MODES = frozenset({"eager", "compiled", "native"})
ROUTE_EXECUTION_MODES = frozenset({"compiled", "eager"})
_DEVICES = ("CPU", "GPU")
FORWARD_SESSION_SUFFIX = "-forward-session"


def plan_route_id(plan_id: str) -> str:
    """Selector used by the ordinary route and training commands for a forward-session plan."""
    return plan_id.removesuffix(FORWARD_SESSION_SUFFIX)


def format_route_table_name(name: str, execution_mode: JsonValue = None) -> str:
    """Render a results-table route label, adding the execution-mode mark where declared."""
    if execution_mode is None:
        return name
    mode = require_string(execution_mode, "execution mode")
    if not mode.strip():
        raise BenchmarkError("BENCH_SCHEMA_TYPE", "execution mode must not be blank")
    return f"{name} ({mode})"


@dataclass(frozen=True, slots=True)
class Route:
    """One registered forward-session route as the preview page shows it."""

    plan_id: str
    family: str
    name: str
    device: str
    family_rank: int
    engine_id: str = ""
    compute_dtype: str = "bf16"
    execution_mode: str | None = None

    @property
    def table_name(self) -> str:
        """Route label for results-table rows, adding the execution-mode mark where declared."""
        return format_route_table_name(self.name, self.execution_mode)

    @property
    def order(self) -> tuple[int, str, int]:
        """Language family, then engine name, then CPU before GPU; never speed."""
        return self.family_rank, self.name.casefold(), _DEVICES.index(self.device)


@dataclass(frozen=True, slots=True)
class Network:
    """One network at one batch size, the plan-id suffix its plans carry and its dimensions.

    A large-batch column without a chosen size has no suffix; its cells say so.
    """

    label: str
    plan_suffix: str | None
    batch_size: int | None = 1
    large: bool = False
    model: JsonObject | None = None
    parameter_count: int | None = None

    @property
    def network(self) -> str:
        """The network's name without its batch: 'Network 1'."""
        return self.label.removesuffix(", large batch")

    @property
    def heading(self) -> str:
        """Network size (weights) and batch size, and what the cells show."""
        size = (
            ""
            if self.parameter_count is None
            else f" ({_millions(self.parameter_count)} M weights, "
            f"{_millions(self.parameter_count * _BF16_BYTES)} MB in BF16)"
        )
        if not self.large:
            return f"{self.network}{size}, batch 1: time per forward pass (ms)"
        batch = "large batch" if self.batch_size is None else f"batch {self.batch_size}"
        return f"{self.network}{size}, {batch}: time per forward pass (ms), examples per second"


# derived: one BF16 weight is two bytes.
_BF16_BYTES = 2
# contract: the page states sizes to three significant figures, like its times.
_SIZE_DIGITS = 3


def _millions(count: int) -> str:
    return f"{count / 1_000_000:.{_SIZE_DIGITS}g}"


def registered_routes(root: Path) -> list[Route]:
    """Every committed forward-session settings file, named and ordered for display."""
    names, families = _route_names(root)
    routes: list[Route] = []
    for path in sorted((root / PLANS_DIRECTORY).glob("*-forward-session.json")):
        settings = load_json(path, "forward-session settings")
        execution = require_object(settings["requested_execution"], "requested execution")
        key = named_route_key(execution)
        entry = names.get(key)
        if entry is None:
            raise BenchmarkError(
                "BENCH_PREVIEW_ROUTE_NAME",
                f"{path.name} has no plain-English name in {NAMES_PATH}",
            )
        family = str(entry["family"])
        raw_mode = entry.get("execution_mode")
        routes.append(
            Route(
                plan_id=require_string(settings["plan_id"], "plan id"),
                family=family,
                name=str(entry["name"]),
                device=str(entry["device"]),
                family_rank=families.index(family),
                engine_id=key[0],
                compute_dtype=require_string(execution["compute_dtype"], "compute type"),
                execution_mode=raw_mode if isinstance(raw_mode, str) else None,
            )
        )
    return sorted(routes, key=lambda route: route.order)


def benchmark_networks(root: Path) -> list[Network]:
    """Each network's batch-1 column, then its large-batch column, labelled from profiles."""
    # Loaded on use, as plan preparation does, so the command line does not import the
    # canonical reference until a page is generated.
    loader = importlib.import_module("..forward_session.workload_profile", __package__)
    large = {
        profile.network_id: profile
        for profile in (
            cast("WorkloadProfile", loader.load_workload_profile(root, Path(path)))
            for path in _large_batch_profiles(root)
        )
    }
    networks: list[Network] = []
    for path in PROFILE_PATHS:
        profile = cast("WorkloadProfile", loader.load_workload_profile(root, path))
        label = "Network " + profile.network_id.removeprefix("network_")
        chosen = large.get(profile.network_id)
        model = require_object(
            load_json(root / path, "workload profile")["model_configuration"], ""
        )
        networks += [
            Network(
                label=label,
                plan_suffix=profile.diagnostic_id,
                model=model,
                parameter_count=profile.parameter_count,
            ),
            Network(
                label=label + ", large batch",
                plan_suffix=None if chosen is None else chosen.diagnostic_id,
                batch_size=None if chosen is None else chosen.batch_size,
                large=True,
                model=model,
                parameter_count=profile.parameter_count,
            ),
        ]
    return networks


def _large_batch_profiles(root: Path) -> list[str]:
    """The selected large-batch profile per network; none until a choice is recorded."""
    path = root / LARGE_BATCH_PATH
    if not path.exists():
        return []
    document = load_json(path, "large-batch choice")
    require_exact_fields(document, frozenset({"schema", "profiles"}), "large-batch choice")
    if document["schema"] != _LARGE_BATCH_SCHEMA:
        raise BenchmarkError("BENCH_PREVIEW_LARGE_BATCH", "large-batch choice version differs")
    return [
        require_string(value, "profile path") for value in require_array(document["profiles"], "")
    ]


def load_route_name_records(root: Path) -> tuple[tuple[dict[str, str], ...], list[str]]:
    """Load and validate benchmarks/route-names.json into closed route records."""
    document = load_json(root / NAMES_PATH, "route names")
    require_exact_fields(document, frozenset({"schema", "family_order", "routes"}), "route names")
    if document["schema"] != _NAMES_SCHEMA:
        raise BenchmarkError("BENCH_PREVIEW_ROUTE_NAME", "route names version differs")
    families = [
        require_string(value, "family") for value in require_array(document["family_order"], "")
    ]
    raw_routes = require_array(document["routes"], "named routes")
    if not raw_routes:
        raise BenchmarkError("BENCH_PREVIEW_ROUTE_NAME", "route names has no routes")
    records: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    allowed = _NAME_FIELDS | _OPTIONAL_NAME_FIELDS
    for value in raw_routes:
        entry = require_object(value, "named route")
        missing = sorted(_NAME_FIELDS - set(entry))
        extra = sorted(set(entry) - allowed)
        if missing or extra:
            parts: list[str] = []
            if missing:
                parts.append("missing fields: " + ", ".join(missing))
            if extra:
                parts.append("unexpected fields: " + ", ".join(extra))
            raise BenchmarkError("BENCH_SCHEMA_FIELDS", "named route has " + "; ".join(parts))
        record = {
            field: require_string(entry[field], f"route {field}") for field in _NAME_FIELDS_ORDERED
        }
        key = (record["engine_id"], record["backend_id"], record["device"])
        if key in seen or record["family"] not in families or record["device"] not in _DEVICES:
            raise BenchmarkError(
                "BENCH_PREVIEW_ROUTE_NAME", f"route name entry {key} is repeated or invalid"
            )
        if "execution_mode" in entry:
            mode = require_string(entry["execution_mode"], "execution mode")
            if mode not in ROUTE_EXECUTION_MODES:
                raise BenchmarkError(
                    "BENCH_PREVIEW_ROUTE_NAME",
                    f"route name entry {key} has invalid execution_mode {mode!r}",
                )
            record["execution_mode"] = mode
        seen.add(key)
        records.append(record)
    return tuple(records), families


def _route_names(root: Path) -> tuple[dict[tuple[str, str, str], dict[str, str]], list[str]]:
    records, families = load_route_name_records(root)
    return {
        (record["engine_id"], record["backend_id"], record["device"]): record for record in records
    }, families
