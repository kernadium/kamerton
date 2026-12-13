"""Pre-parser resource bounds shared by JSON document readers and publishers."""

from __future__ import annotations

from typing import cast

MAXIMUM_JSON_BYTES = 16 * 1024 * 1024
MAXIMUM_JSON_DEPTH = 64
MAXIMUM_JSON_NODES = 100_000
MAXIMUM_JSON_ARRAY_ITEMS = 4_096
MAXIMUM_JSON_STRING_CHARACTERS = 1 << 20
# Aggregate observations repeat already bounded leaf documents. With W warmups,
# P pairs and S samples/arm, the declared doubling ceiling is
# C=1+floor(log2(maximum_steps/N_start)), with 1 <= C <= 12 (N_start >= 2,
# maximum_steps <= 4096). Raw/report retain at most
# C*(2*W + 2*P*S) + 2*W + 2*P*S sample occurrences, including copied warmup
# and fresh score (also bounds score-only frozen warmup); boundaries contribute
# another 2*P*(C+1) records. Admission
# permits W,S <= 10000 and P <= 64. Variable-size host telemetry prevents a
# smaller fixed nodes/sample claim. This bound already exceeds the byte cap,
# even before leaf-record fields. Each lexical node consumes at least one input
# byte, so the unchanged document byte cap is the tighter aggregate envelope.
# Every array item likewise consumes at least one input byte. Adaptive warmup
# concatenates both arms (up to2*W items); aggregate arrays use that same byte-
# dominated ceiling. Request/worker-leaf array4096/node100000, depth and string
# caps are unchanged. No plan, MEAS selection or public schema is changed.
MAXIMUM_AGGREGATE_JSON_NODES = MAXIMUM_JSON_BYTES
MAXIMUM_AGGREGATE_JSON_ARRAY_ITEMS = MAXIMUM_JSON_BYTES


class JsonStructureError(ValueError):
    """Internal lexical refusal; jsonio owns the public error taxonomy."""


def preflight_json_structure(
    decoded: str,
    description: str,
    *,
    maximum_nodes: int = MAXIMUM_JSON_NODES,
    maximum_array_items: int = MAXIMUM_JSON_ARRAY_ITEMS,
    maximum_string_characters: int = MAXIMUM_JSON_STRING_CHARACTERS,
) -> None:
    """Count keys and values before a recursive parser or create-once publication."""
    frames: list[list[str | int]] = []
    nodes = 0
    index = 0
    while index < len(decoded):
        character = decoded[index]
        if character.isspace() or character in ",:":
            index += 1
            continue
        if character in "]}":
            if frames:
                frames.pop()
            index += 1
            continue
        nodes = _count_json_node(frames, nodes, maximum_nodes, maximum_array_items, description)
        if character in "[{":
            frames.append(["array" if character == "[" else "object", 0])
            if len(frames) > MAXIMUM_JSON_DEPTH:
                raise JsonStructureError(f"{description} exceeds maximum depth")
            index += 1
        elif character == '"':
            index = _after_json_string(decoded, index + 1, description, maximum_string_characters)
        else:
            while (
                index < len(decoded)
                and not decoded[index].isspace()
                and decoded[index] not in ",:[]{}"
            ):
                index += 1


def _count_json_node(
    frames: list[list[str | int]],
    nodes: int,
    maximum: int,
    maximum_array_items: int,
    description: str,
) -> int:
    nodes += 1
    if nodes > maximum:
        raise JsonStructureError(f"{description} has too many nodes")
    if frames and frames[-1][0] == "array":
        count = cast(int, frames[-1][1]) + 1
        frames[-1][1] = count
        if count > maximum_array_items:
            raise JsonStructureError(f"{description} has an oversized array")
    return nodes


def _after_json_string(decoded: str, index: int, description: str, maximum: int) -> int:
    characters = 0
    while index < len(decoded):
        current = decoded[index]
        if current == '"':
            return index + 1
        if current == "\\":
            index += 1
            if index >= len(decoded):
                return index
        characters += 1
        if characters > maximum:
            raise JsonStructureError(f"{description} has an oversized string")
        index += 1
    return index
