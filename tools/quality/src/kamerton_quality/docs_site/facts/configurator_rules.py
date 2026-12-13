"""The model calculator's combination rules, checked before they are published.

The rules live in one data file. Each one names when it holds, a verdict ("not_possible",
"not_recommended" or "unusual"), a guided and an expert reason, and its basis: a decision file
by its identifier, or first principles with the argument written in the expert reason. A rule
with no basis, an unknown clause or an unknown role fails the build, so no rule is invented
silently and none is mistyped into a rule that never fires.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

SCHEMA = "kamerton.docs-configurator-rules/v1"
VERDICTS = frozenset({"not_possible", "not_recommended", "unusual"})
ROLES = frozenset({"master", "working", "activations", "optimizer_state"})
FAMILIES = frozenset({"float", "integer", "quantized"})
TASKS = frozenset({"training", "inference"})
_FIELDS = frozenset({"id", "verdict", "when", "title", "guided", "expert", "basis"})
_TEXTS = ("title", "guided", "expert", "basis")
_RULE_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_DECISION = re.compile(r"\b[A-Z]+(?:-[A-Z]+)*-\d{3}\b")
_FIRST_PRINCIPLES = "First principles"
_PAIR = 2
_BAD_ID = "id must be lower-case words joined by hyphens"
_BAD_TEXT = "title, guided, expert and basis must be non-empty text"


def rules_path(source: Path) -> Path:
    return source / "data/configurator-rules.json"


def load_configurator_rules(source: Path) -> dict[str, object]:
    """The rules file, after every rule has been checked; raises ValueError naming the rule."""
    document = json.loads(rules_path(source).read_bytes())
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError(f"configurator rules: schema must be {SCHEMA}")
    rules = document.get("rules")
    if not isinstance(rules, list) or not rules:
        raise ValueError("configurator rules: 'rules' must be a non-empty list")
    seen: set[str] = set()
    for index, rule in enumerate(rules):
        name = rule.get("id", f"#{index}") if isinstance(rule, dict) else f"#{index}"
        problem = _rule_problem(rule, seen)
        if problem:
            raise ValueError(f"configurator rule {name}: {problem}")
        seen.add(rule["id"])
    return document


def _rule_problem(rule: object, seen: set[str]) -> str:
    if not isinstance(rule, dict) or set(rule) != _FIELDS:
        return "fields must be exactly " + ", ".join(sorted(_FIELDS))
    texts = [rule[key] for key in _TEXTS]
    checks = (
        (isinstance(rule["id"], str) and bool(_RULE_ID.fullmatch(rule["id"])), _BAD_ID),
        (rule["id"] not in seen, "id is used twice"),
        (rule["verdict"] in VERDICTS, "verdict must be one of " + ", ".join(sorted(VERDICTS))),
        (all(isinstance(text, str) and text.strip() for text in texts), _BAD_TEXT),
        (_cites(rule["basis"]), "basis must cite a decision file or start with 'First principles'"),
        (isinstance(rule["when"], list) and bool(rule["when"]), "'when' must be a non-empty list"),
    )
    failed = next((message for passed, message in checks if not passed), "")
    if failed:
        return failed
    return next((problem for clause in rule["when"] if (problem := _clause_problem(clause))), "")


def _cites(basis: object) -> bool:
    return isinstance(basis, str) and bool(
        _DECISION.search(basis) or basis.startswith(_FIRST_PRINCIPLES)
    )


def _is_pair(value: object) -> bool:
    return isinstance(value, list) and len(value) == _PAIR


def _clause_problem(clause: object) -> str:
    if not isinstance(clause, dict) or len(clause) != 1:
        return "each clause must have exactly one key"
    [(kind, value)] = clause.items()
    valid = {
        "task": lambda: value in TASKS,
        "wider": lambda: _is_pair(value) and set(value) <= ROLES,
        "narrower_than": lambda: (
            _is_pair(value) and value[0] in ROLES and type(value[1]) is int and value[1] > 0
        ),
        "family": lambda: (
            _is_pair(value)
            and value[0] in ROLES
            and isinstance(value[1], list)
            and bool(value[1])
            and set(value[1]) <= FAMILIES
        ),
    }.get(kind)
    if valid is None:
        return f"unknown clause '{kind}'"
    return "" if valid() else f"clause '{kind}' has invalid arguments: {value!r}"
