"""Exact initial hybrid-q8 state at its first blockwise eligibility extent."""

import json
import struct
from pathlib import Path
from typing import cast

import pytest

from kamerton_triton.configuration import OptimizerVariant
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.ordinary_init import execute_ordinary_init
from kamerton_triton.tensorpack import read_tensor_pack
from tests.runner.ordinary.init.ordinary_init_test_support import (
    init_document,
    install_init_host_boundary,
)


class WhenInitCreatesBlockwiseQ8State:
    def should_publish_exact_zero_codes_scales_and_fresh_ages_at_the_threshold(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: 64-by-64 matrices at OPT-STATE-001's exact 4096-element q8 threshold
        document = init_document(tmp_path, variant=OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT)
        configuration = cast(dict[str, object], document["configuration"])
        model = cast(dict[str, object], configuration["model_configuration"])
        model.update(model_width=64, intermediate_width=64)
        install_init_host_boundary(monkeypatch)

        # When: real initializer, state inventory and serializer run behind host device storage
        report = execute_ordinary_init(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: all three block projections have exact signed/unsigned zeros and fresh ages
        assert report.exit_code == 0, report.error
        reference = next(
            item for item in report.outputs if item.name == "initial_optimizer_state_tensorpack"
        )
        records = read_tensor_pack(
            (tmp_path / reference.path).read_bytes(), reference.sha256, FORWARD_RESOURCE_BUDGET
        )
        codes = [item for item in records.records if item.name.endswith(".moment_code")]
        scales = [item for item in records.records if item.name.endswith(".moment_scale")]
        assert len(codes) == 6 and len(scales) == 6
        for record in codes:
            # OPT-STATE-001 has one signed zero, code 127 (not 128).
            assert record.payload == bytes([127 if ".first_moment." in record.name else 0]) * 4096
        for record in scales:
            assert record.payload == bytes(16 * 4)
        ages = [item for item in records.records if item.name.endswith("beta_product")]
        assert len(ages) == 2
        for record in ages:
            assert all(value == (1.0,) for value in struct.iter_unpack("<f", record.payload))
        assert records.find("optimizer_state.update_count").payload == bytes(8)
