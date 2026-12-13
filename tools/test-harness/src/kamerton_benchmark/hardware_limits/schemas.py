"""Only the two private standalone producer formats, not public MEAS schemas."""

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from ..jsonio import MAXIMUM_JSON_BYTES, JsonObject, JsonValue, parse_json_bytes
from .errors import ConfigurationError


class SchemaName(StrEnum):
    CPU_ROOF_PROBE_REPORT = "cpu-roof-probe-report"
    ROOF_PROBE_REPORT = "roof-probe-report"


@dataclass(frozen=True, slots=True)
class ValidatedJsonArtifact:
    document: JsonObject
    sha256: str


@dataclass(frozen=True, slots=True)
class SchemaRepository:
    """Compatibility boundary for the reused B verifier, closed to two local schemas."""

    @classmethod
    def project_default(cls) -> SchemaRepository:
        return cls()

    def load_validated_artifact(self, name: SchemaName, path: str | Path) -> ValidatedJsonArtifact:
        if type(name) is not SchemaName:
            raise ConfigurationError("unknown standalone probe schema")
        source = Path(path)
        with source.open("rb") as stream:
            raw = stream.read(MAXIMUM_JSON_BYTES + 1)
        document = parse_json_bytes(raw, "standalone hardware-limit report")
        schema = json.loads(
            (Path(__file__).parent / "probe_schemas" / f"{name.value}.schema.json").read_bytes()
        )
        shared = json.loads(
            (Path(__file__).parent / "probe_schemas/source-fields.schema.json").read_bytes()
        )
        registry = Registry().with_resource(
            "source-fields.schema.json", Resource.from_contents(shared)
        )
        errors = sorted(
            Draft202012Validator(schema, registry=registry).iter_errors(document), key=str
        )
        if errors:
            raise ConfigurationError(f"standalone probe schema differs: {errors[0].message}")
        return ValidatedJsonArtifact(document, hashlib.sha256(raw).hexdigest())


__all__ = ["JsonObject", "JsonValue", "SchemaName", "SchemaRepository", "ValidatedJsonArtifact"]
