"""Authenticate embedded probe build inputs, never today's checkout as an old binary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from kamerton_smoke.input_ownership import SourceInputError
from kamerton_smoke.native_probe_inputs import verify_probe_source

from ..errors import ConfigurationError
from ..schemas import JsonObject


def verified_probe_source(root: Path, source: object, target: str) -> JsonObject:
    """Replay the actual source-owned configured projection before report admission."""
    try:
        return cast(JsonObject, verify_probe_source(root, source, target))
    except (SourceInputError, ValueError, OSError, KeyError) as error:
        raise ConfigurationError(
            "native probe build source binding refused: " + str(error)
        ) from error


def source_json(source: JsonObject) -> str:
    """Same ASCII canonical ordering as the CMake producer's embedded object."""
    return json.dumps(source, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
