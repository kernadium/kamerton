"""The engine admits model-sized packs under the configured shape budget."""

import hashlib
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensor_records
from kamerton_python_shared.data_type.artifact_budgets import record_budget
from kamerton_python_shared.runner.artifact_formats import TENSORPACK_FORMAT

from kamerton_pytorch.artifacts import read_source
from kamerton_pytorch.request_admission import read_pack


def test_should_preserve_parameter_bytes_when_pack_exceeds_sixteen_mib(
    tmp_path: Path,
) -> None:
    # Given: a single FP32 matrix whose payload alone is 16 MiB, before the file header.
    shape = (2048, 2048)
    record = TensorRecord(
        name="weights", dtype=TensorDType.FP32, shape=shape, payload=bytes(4 * 2048**2)
    )
    budget = record_budget(((record.name, 4, shape),))
    payload = encode_tensor_records((record,), budget)
    path = tmp_path / "weights.tpk"
    path.write_bytes(payload)
    source = RequestArtifactReference(
        name="parameters",
        contract_id=TENSORPACK_FORMAT[0],
        media_type=TENSORPACK_FORMAT[1],
        path=path.name,
        byte_count=str(len(payload)),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    # When: both public verbs' shared admission path reads the real file.
    read = partial(read_source, tmp_path)
    assert read_pack(source, budget, read) == (record,)
    # Then: neither the model extent nor the content binding can be bypassed.
    with pytest.raises(ValueError, match="configured pack extent"):
        read_pack(replace(source, byte_count=str(len(payload) - 1)), budget, read)
    with pytest.raises(OSError, match="declared contents"):
        read_pack(replace(source, sha256="0" * 64), budget, read)
