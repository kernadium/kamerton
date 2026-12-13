# Shared transport/authentication only. Numerical judging remains canonical-owned.
const CALIBRATED_NORM2_SOURCE_SHA256 = "bed2d0ba0ceef26ce403e4e50f2ef98e9ac672b511d306a9373ad017e57ea15c"

const CALIBRATED_COMPARISON_JUDGE_PRELUDE = raw"""
import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.tensorpack import TensorPackResourceBudget, decode_tensorpack


def payload(blob):
    raw = bytes.fromhex(blob["payload_hex"])
    if len(raw) != blob["byte_count"] or hashlib.sha256(raw).hexdigest() != blob["sha256"]:
        raise ValueError("Julia comparison transport identity differs")
    return raw


def records(blob):
    raw = payload(blob)
    return decode_tensorpack(raw, expected_sha256=blob["sha256"],
        resource_budget=TensorPackResourceBudget(maximum_file_byte_count=len(raw),
            maximum_tensor_count=len(raw)//64, maximum_total_payload_byte_count=len(raw)))


def finite_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [finite_json(item) for item in value]
    return value

"""

const CALIBRATED_COMPARISON_JUDGE_OUTPUT = raw"""
print(json.dumps(finite_json([judge(phase) for phase in json.load(sys.stdin)]), allow_nan=False))
"""
