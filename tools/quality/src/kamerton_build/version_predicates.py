"""Stdlib-only version predicate parser and matcher for native toolchain checks.

Supports explicit predicates:
- Exact: ``==1.99.1``, ``==0.2.dev2``, ``==24.0.0git``, ``==Mojo 1.2.0 (2016d0cd)``
- Series: ``==3.14.*`` (requires a patch/pre/dev component within the fixed prefix)
- Minimum: ``>=100``, ``>=3.28``
- Bounded: ``>=100,<120`` or ``>=13.3,<=16.2.1``

Valid PEP 440 prereleases and dev releases are admitted within range/series bounds while
out-of-range previews (for example ``99.9rc1`` or ``100.0rc1`` against ``>=100``, or
``120.0rc1`` against ``<120``) are refused. Opaque/unparseable build strings fail closed on
range and series operators and compare as exact revision-bearing text under ``==`` only.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NoReturn

_PEP440_PATTERN = re.compile(
    r"^v?"
    r"(?:(?P<epoch>[0-9]+)!)?"
    r"(?P<release>[0-9]+(?:\.[0-9]+)*)"
    r"(?:[-_.]?(?P<pre_l>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_n>[0-9]+)?)?"
    r"(?:(?:-(?P<post_n1>[0-9]+))|(?:[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>[0-9]+)?))?"
    r"(?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>[0-9]+)?)?"
    r"(?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?$",
    re.IGNORECASE | re.ASCII,
)
_PRE_CANONICAL = {
    "a": ("a", 0),
    "alpha": ("a", 0),
    "b": ("b", 1),
    "beta": ("b", 1),
    "c": ("rc", 2),
    "pre": ("rc", 2),
    "preview": ("rc", 2),
    "rc": ("rc", 2),
}
_SERIES_PREFIX = re.compile(r"^[0-9]+(?:\.[0-9]+)+$", re.ASCII)
_DOTTED_TOKEN = re.compile(
    r"(?<![\w./+-])v?([0-9]+(?:\.[0-9]+)+(?:[A-Za-z0-9._+-]*[A-Za-z0-9])?)(?![\w./-])",
    re.ASCII,
)
_CC_TAGGED_BANNER = re.compile(
    r"^(?:[A-Za-z0-9_.-]+-)?(?:cc|gcc|c\+\+|g\+\+)(?:-[0-9]+(?:\.[0-9]+)?)?"
    r"\s+\([^()]+\)(?:\s+(\S+)|\s*$)",
    re.ASCII,
)
_LINE_INTEGER_VERSION = re.compile(
    r"^[A-Za-z][A-Za-z0-9_.-]*(?:\s+version)?\s+v?"
    r"([0-9]+(?:(?:a|b|c|rc|alpha|beta|pre|preview|post|rev|r|dev)[0-9._-]*)?)(?:\s|$)",
    re.IGNORECASE | re.ASCII,
)
_VERSION_FIELD_LINE = re.compile(r"\bversion\s+(.+)$", re.IGNORECASE | re.ASCII)
_TOOL_PREFIX_FIELD = re.compile(r"^[A-Za-z][A-Za-z0-9_./-]*\s+([0-9].*)$", re.ASCII)
_MAJOR_MINOR = re.compile(r"^[0-9]+\.[0-9]+$", re.ASCII)
ROUTE_TOOL_VERSION_SCOPES = frozenset({"cpu", "gpu"})


@dataclass(frozen=True, slots=True)
class ParsedVersion:
    """Normalized PEP 440 version value with total comparison ordering."""

    epoch: int
    release: tuple[int, ...]
    pre: tuple[str, int] | None = None
    post: int | None = None
    dev: int | None = None
    local: str | None = None

    @property
    def normalized_release(self) -> tuple[int, ...]:
        end = len(self.release)
        while end > 1 and self.release[end - 1] == 0:
            end -= 1
        return self.release[:end]

    @property
    def is_prerelease(self) -> bool:
        return self.pre is not None or self.dev is not None

    def compare_key(
        self,
    ) -> tuple[int, tuple[int, ...], tuple[int, int, int], tuple[int, int], tuple[int, int]]:
        """PEP 440 ordering key for public version components (excluding local segment)."""
        if self.pre is None and self.post is None and self.dev is not None:
            pre_key = (-1, 0, 0)
            post_key = (-1, 0)
            dev_key = (0, self.dev)
        else:
            if self.pre is None:
                pre_key = (1, 0, 0)
            else:
                pre_key = (0, _PRE_CANONICAL[self.pre[0]][1], self.pre[1])
            post_key = (0, 0) if self.post is None else (1, self.post)
            dev_key = (1, 0) if self.dev is None else (0, self.dev)
        return (self.epoch, self.normalized_release, pre_key, post_key, dev_key)


@dataclass(frozen=True, slots=True)
class Clause:
    """One explicit comparison clause inside a version predicate."""

    operator: Literal["==", ">=", "<", "<="]
    raw_target: str
    parsed: ParsedVersion | None
    series_prefix: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class VersionPredicate:
    """Validated version predicate supporting parsed PEP 440 or opaque exact text."""

    raw: str
    clauses: tuple[Clause, ...]
    opaque_exact: str | None = None


def parse_pep440(text: str) -> ParsedVersion | None:
    """Parse a valid PEP 440 version string, returning None for opaque/unparseable text."""
    candidate = text.strip()
    match = _PEP440_PATTERN.fullmatch(candidate)
    if match is None:
        return None
    epoch = int(match.group("epoch") or 0)
    release = tuple(int(part) for part in match.group("release").split("."))
    pre_label = match.group("pre_l")
    pre = (
        (_PRE_CANONICAL[pre_label.lower()][0], int(match.group("pre_n") or 0))
        if pre_label is not None
        else None
    )
    post_text = match.group("post_n1")
    if post_text is not None:
        post: int | None = int(post_text)
    elif match.group("post_l") is not None:
        post = int(match.group("post_n2") or 0)
    else:
        post = None
    dev = int(match.group("dev_n") or 0) if match.group("dev_l") is not None else None
    local_raw = match.group("local")
    local = re.sub(r"[-_]+", ".", local_raw.lower()) if local_raw is not None else None
    return ParsedVersion(epoch, release, pre, post, dev, local)


def _parse_single_exact(raw: str, target: str) -> VersionPredicate:
    if not target:
        raise ValueError(f"Version predicate missing target: {raw!r}")
    if target.endswith(".*"):
        prefix_text = target[:-2]
        if _SERIES_PREFIX.fullmatch(prefix_text) is None:
            raise ValueError(f"Series predicate requires numeric major.minor.* prefix, got {raw!r}")
        prefix = tuple(int(part) for part in prefix_text.split("."))
        return VersionPredicate(raw, (Clause("==", target, None, prefix),))
    parsed = parse_pep440(target)
    if parsed is None:
        return VersionPredicate(raw, (Clause("==", target, None),), opaque_exact=target)
    return VersionPredicate(raw, (Clause("==", target, parsed),))


def _parse_bound_clause(raw: str, token: str) -> Clause:
    if token.startswith(">="):
        operator: Literal[">=", "<", "<="] = ">="
        target = token[2:].strip()
    elif token.startswith("<="):
        operator = "<="
        target = token[2:].strip()
    elif token.startswith("<"):
        operator = "<"
        target = token[1:].strip()
    else:
        raise ValueError(
            f"Unsupported version predicate clause {token!r} in {raw!r}; "
            "use ==, ==X.Y.*, >=, >=X,<Y, or >=X,<=Y."
        )
    if not target or target.endswith(".*"):
        raise ValueError(f"Range predicate target must be a concrete PEP 440 version: {raw!r}")
    parsed = parse_pep440(target)
    if parsed is None:
        raise ValueError(
            f"Range predicate refuses opaque/unparseable version {target!r} in {raw!r}; "
            "use exact == for opaque build strings."
        )
    return Clause(operator, target, parsed)


def parse_predicate(text: str) -> VersionPredicate:
    """Parse and validate an explicit version predicate; refuse implicit or invalid forms."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Version predicate must be a non-empty string.")
    raw = text.strip()
    if raw.startswith("=="):
        target = raw[2:].strip()
        if "," in target and parse_pep440(target) is None and "(" not in target:
            raise ValueError(f"Exact predicate cannot combine comma clauses: {raw!r}")
        return _parse_single_exact(raw, target)
    parts = [part.strip() for part in raw.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError(f"Malformed version predicate: {raw!r}")
    clauses = tuple(_parse_bound_clause(raw, part) for part in parts)
    lowers = [clause for clause in clauses if clause.operator == ">="]
    uppers = [clause for clause in clauses if clause.operator in {"<", "<="}]
    if len(lowers) > 1 or len(uppers) > 1:
        raise ValueError(f"Duplicate range operator in version predicate: {raw!r}")
    if lowers and uppers:
        assert lowers[0].parsed is not None and uppers[0].parsed is not None
        if lowers[0].parsed.compare_key() >= uppers[0].parsed.compare_key():
            raise ValueError(f"Lower bound must be strictly less than upper bound: {raw!r}")
    return VersionPredicate(raw, clauses)


def _matches_clause(clause: Clause, candidate: ParsedVersion) -> bool:
    if clause.series_prefix is not None:
        prefix = clause.series_prefix
        return (
            candidate.epoch == 0
            and len(candidate.release) > len(prefix)
            and candidate.release[: len(prefix)] == prefix
        )
    target = clause.parsed
    assert target is not None
    if clause.operator == "==":
        return candidate.compare_key() == target.compare_key() and candidate.local == target.local
    if clause.operator == ">=":
        return candidate.compare_key() >= target.compare_key()
    if clause.operator == "<=":
        return candidate.compare_key() <= target.compare_key()
    # PEP 440 exclusive upper bound <V refuses prereleases of V itself when V is a final release.
    if (
        not target.is_prerelease
        and candidate.epoch == target.epoch
        and candidate.normalized_release == target.normalized_release
        and candidate.is_prerelease
    ):
        return False
    return candidate.compare_key() < target.compare_key()


def match_version(predicate_or_text: VersionPredicate | str, observed_version: str) -> bool:
    """Match one direct observed version string against a predicate."""
    predicate = (
        predicate_or_text
        if isinstance(predicate_or_text, VersionPredicate)
        else parse_predicate(predicate_or_text)
    )
    candidate_text = observed_version.strip()
    if not candidate_text:
        return False
    if predicate.opaque_exact is not None:
        return candidate_text == predicate.opaque_exact
    parsed = parse_pep440(candidate_text)
    if parsed is None:
        return False
    return all(_matches_clause(clause, parsed) for clause in predicate.clauses)


def _first_nonempty_line(output: str) -> str | None:
    for line in output.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def _extract_line_version(stripped: str) -> str | None:
    found = _DOTTED_TOKEN.search(stripped)
    if found is not None:
        return found.group(1)
    if parse_pep440(stripped) is not None:
        return stripped[1:] if stripped[:1] in {"v", "V"} else stripped
    labeled = _LINE_INTEGER_VERSION.match(stripped)
    return labeled.group(1) if labeled is not None else None


def extract_probe_version(output: str) -> str | None:
    """Extract the first version token; a tagged compiler line takes the full post-tag field."""
    first_nonempty = True
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if first_nonempty:
            first_nonempty = False
            tagged = _CC_TAGGED_BANNER.match(stripped)
            if tagged is not None:
                return tagged.group(1)
        token = _extract_line_version(stripped)
        if token is not None:
            return token
    return None


def _extract_opaque_candidates(observed_output: str) -> tuple[tuple[str, ...], str | None]:
    """Identify the whole opaque version field (never substring matching)."""
    for line in observed_output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        matched = _VERSION_FIELD_LINE.search(stripped)
        if matched is not None:
            field = matched.group(1).strip()
            return (stripped, field), field
    first = _first_nonempty_line(observed_output)
    if first is None:
        return (), None
    prefixed = _TOOL_PREFIX_FIELD.match(first)
    if prefixed is not None:
        field = prefixed.group(1).strip()
        return (first, field), field
    return (first,), first


def match_probe_output(
    predicate_or_text: VersionPredicate | str, observed_output: str
) -> tuple[bool, str | None]:
    """Evaluate raw CLI --version output against a predicate; return (matched, observed_label)."""
    predicate = (
        predicate_or_text
        if isinstance(predicate_or_text, VersionPredicate)
        else parse_predicate(predicate_or_text)
    )
    if predicate.opaque_exact is not None:
        candidates, label = _extract_opaque_candidates(observed_output)
        matched = predicate.opaque_exact in candidates
        return matched, predicate.opaque_exact if matched else label
    token = extract_probe_version(observed_output)
    if token is None:
        return False, _first_nonempty_line(observed_output)
    return match_version(predicate, token), token


def family_predicate(pin_format: str, family: str, required_version: str) -> str:
    """Convert a native pin file's declared version into an explicit predicate."""
    version = required_version.strip()
    if pin_format == "cmake":
        return f">={version}"
    if family == "python" and _MAJOR_MINOR.fullmatch(version) is not None:
        return f"=={version}.*"
    return f"=={version}"


@dataclass(frozen=True, slots=True)
class EffectiveToolVersions:
    """Resolved supporting-tool version predicates and reasons for one family and route."""

    requirements: dict[str, str]
    reasons: dict[str, str]


def effective_tool_versions(
    metadata: Mapping[str, Any], route: str | None
) -> EffectiveToolVersions:
    """Return effective tool predicates and reasons for a family and optional route."""
    requirements = dict(metadata.get("tool_versions", {}))
    reasons = dict(metadata.get("tool_version_reasons", {}))
    if route is not None:
        requirements.update(metadata.get("route_tool_versions", {}).get(route, {}))
        reasons.update(metadata.get("route_tool_version_reasons", {}).get(route, {}))
    return EffectiveToolVersions(requirements=requirements, reasons=reasons)


def _validate_tool_predicate_map(
    raw_map: object,
    allowed_tools: frozenset[str],
    field: str,
    on_error: Callable[[str], NoReturn],
    *,
    require_nonempty: bool = False,
) -> dict[str, str]:
    if not isinstance(raw_map, dict) or (require_nonempty and not raw_map):
        on_error(field)
    validated: dict[str, str] = {}
    for tool, requirement in raw_map.items():
        if (
            not isinstance(tool, str)
            or tool not in allowed_tools
            or not isinstance(requirement, str)
        ):
            on_error(field)
        try:
            parse_predicate(requirement)
        except ValueError:
            on_error(field)
        validated[tool] = requirement
    return validated


def _validate_reason_map(
    raw_reasons: object,
    allowed_tools: frozenset[str],
    field: str,
    on_error: Callable[[str], NoReturn],
    *,
    require_exact_keys: bool = False,
) -> None:
    if not isinstance(raw_reasons, dict):
        on_error(field)
    if require_exact_keys and set(raw_reasons) != allowed_tools:
        on_error(field)
    if any(
        not isinstance(tool, str)
        or tool not in allowed_tools
        or not isinstance(reason, str)
        or not reason.strip()
        for tool, reason in raw_reasons.items()
    ):
        on_error(field)


def _validate_route_predicates(
    metadata: Mapping[str, Any],
    allowed_tools: frozenset[str],
    on_error: Callable[[str], NoReturn],
) -> dict[str, dict[str, str]]:
    if "route_tool_versions" not in metadata:
        return {}
    raw_routes = metadata["route_tool_versions"]
    if not isinstance(raw_routes, dict) or not raw_routes:
        on_error("route_tool_versions")
    validated: dict[str, dict[str, str]] = {}
    for route_name, route_map in raw_routes.items():
        if route_name not in ROUTE_TOOL_VERSION_SCOPES:
            on_error("route_tool_versions")
        validated[route_name] = _validate_tool_predicate_map(
            route_map,
            allowed_tools,
            "route_tool_versions",
            on_error,
            require_nonempty=True,
        )
    return validated


def _validate_route_reasons(
    metadata: Mapping[str, Any],
    route_versions: Mapping[str, Mapping[str, str]],
    on_error: Callable[[str], NoReturn],
) -> None:
    if not route_versions and "route_tool_version_reasons" not in metadata:
        return
    raw_reasons = metadata.get("route_tool_version_reasons")
    if not isinstance(raw_reasons, dict) or set(raw_reasons) != set(route_versions):
        on_error("route_tool_version_reasons")
    for route_name, route_map in route_versions.items():
        _validate_reason_map(
            raw_reasons.get(route_name),
            frozenset(route_map),
            "route_tool_version_reasons",
            on_error,
            require_exact_keys=True,
        )


def validate_family_tool_versions(
    metadata: Mapping[str, Any], on_error: Callable[[str], NoReturn]
) -> None:
    """Validate default and route-scoped tool version predicates and reasons for one family."""
    versions = _validate_tool_predicate_map(
        metadata.get("tool_versions", {}),
        frozenset(metadata["tools"]),
        "tool_versions",
        on_error,
    )
    _validate_reason_map(
        metadata.get("tool_version_reasons", {}),
        frozenset(versions),
        "tool_version_reasons",
        on_error,
    )
    route_versions = _validate_route_predicates(metadata, frozenset(versions), on_error)
    _validate_route_reasons(metadata, route_versions, on_error)


def validate_route_tool_scopes(
    families: Mapping[str, Mapping[str, Any]],
    components: Sequence[Mapping[str, Any]],
    on_error: Callable[[str, str], NoReturn],
) -> None:
    """Ensure route_tool_versions only target routes offered by a mixed component in that family."""
    offered: dict[str, set[str]] = {}
    for row in components:
        development = row.get("development")
        if not isinstance(development, dict) or development.get("route") != "mixed":
            continue
        family = str(development["family"])
        routes = offered.setdefault(family, set())
        if development.get("command_routes"):
            routes.update(("cpu", "gpu"))
        elif development.get("standalone_cpu_gates"):
            routes.add("cpu")
    for family, metadata in families.items():
        route_versions = metadata.get("route_tool_versions", {})
        if route_versions and not set(route_versions) <= offered.get(family, set()):
            on_error(family, "route_tool_versions")
