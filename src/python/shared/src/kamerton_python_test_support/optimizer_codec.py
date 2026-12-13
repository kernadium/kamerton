"""Adversarial codec-identity fixtures for descriptor refusal tests."""

import ast
import hashlib
import json
from typing import Never

import rfc8785
from kamerton_canonical.optimizer.state_persistence.state_artifact import PayloadIdentity


def mismatched_q8_descriptor(payload: bytes) -> tuple[bytes, PayloadIdentity]:
    """Make self-consistent mismatched-codec bytes from a genuine current descriptor."""
    document = json.loads(payload)
    projection = document["optimizer_state_compatibility"]
    assert projection["optimizer_state_codec_id"] == "dynamic_blockwise_q8_moment_tensors_v1"
    projection["optimizer_state_codec_id"] = "unknown_q8_codec_a"
    document["optimizer_state_compatibility_sha256"] = hashlib.sha256(
        rfc8785.dumps(projection)
    ).hexdigest()
    encoded = rfc8785.dumps(document)
    return encoded, PayloadIdentity(
        byte_count=len(encoded), sha256=hashlib.sha256(encoded).hexdigest()
    )


def contained_decode_tripwire(*_arguments: object, **_keywords: object) -> Never:
    raise AssertionError("mismatched q8 codec identity reached contained TensorPack decode")


def table_entry_zero_tests(source: str) -> list[int]:
    """Locate a scale comparison using a table entry; narrow source-regression control only."""
    violations: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Compare):
            continue
        operands = [node.left, *node.comparators]
        if not any("scale" in ast.unparse(value) for value in operands):
            continue
        reads = (
            leaf
            for value in operands
            for leaf in ast.walk(value)
            if isinstance(leaf, (ast.Subscript, ast.Call))
        )
        if any(
            "codebook" in ast.unparse(leaf.value if isinstance(leaf, ast.Subscript) else leaf.func)
            for leaf in reads
        ):
            violations.append(node.lineno)
    return violations
