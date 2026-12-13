"""Independent optimizer readback: exact products and adjacent malformed-storage controls."""

import subprocess
import sys
from collections.abc import Mapping
from dataclasses import replace
from math import prod
from typing import cast

import numpy as np
import pytest

from kamerton_canonical.configuration import ModelConfiguration, OptimizerVariant
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.engine import ParameterSpec, parameter_specs
from kamerton_canonical.optimizer.state_persistence.codec import BlockwiseMomentEncoding
from kamerton_canonical.optimizer.state_persistence.storage import (
    AdamW32Payload,
    HybridBlockwiseAdamW8bitPayload,
    OptimizerPayload,
    StoredMoment,
)
from witnesses.pytorch_witnesses import pytorch_optimizer_metrics as metrics

# Existing literal q8 KAT geometry: five 4097-element matrices, sixteen full blocks plus one.
_ELEMENT_COUNT = 4097
_BLOCK_SIZE = 256
_BLOCK_COUNT = 17
_OUTPUT_WEIGHT = "output_projection.weight"
_FIRST_ENDPOINT_TWICE = 0xBFFE3333
_SECOND_PENULTIMATE_TWICE = 0x3FFF199A


def _configuration() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=241,
        model_width=17,
        intermediate_width=241,
        block_count=1,
        output_width=241,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def _encoding(spec: ParameterSpec, *, second: bool) -> BlockwiseMomentEncoding:
    return BlockwiseMomentEncoding(
        kind="unsigned_second_moment" if second else "signed_first_moment",
        moment_code=np.full(spec.shape, 255, dtype=np.uint8),
        moment_scale=np.ones((prod(spec.shape) + _BLOCK_SIZE - 1) // _BLOCK_SIZE, dtype=np.float32),
    )


def _payload(*, hybrid: bool) -> OptimizerPayload:
    registries: list[dict[str, StoredMoment]] = [
        {
            spec.name: (
                _encoding(spec, second=second)
                if hybrid and spec.kind == "matrix_weight"
                else np.full(spec.shape, 0.25, dtype=np.float32)
            )
            for spec in parameter_specs(_configuration())
        }
        for second in (False, True)
    ]
    if hybrid:
        return HybridBlockwiseAdamW8bitPayload(
            first_moment=registries[0], second_moment=registries[1]
        )
    return AdamW32Payload(
        first_moment=cast(Mapping[str, FloatTensor], registries[0]),
        second_moment=cast(Mapping[str, FloatTensor], registries[1]),
    )


def _read(payload: OptimizerPayload, *, hybrid: bool = False) -> tuple[dict[str, FloatTensor], ...]:
    return metrics.independent_moment_registries(
        configuration=_configuration(),
        optimizer_variant="hybrid_blockwise_adamw8bit" if hybrid else "adamw32",
        payload=payload,
    )


@pytest.mark.parametrize("second", (False, True), ids=("signed", "unsigned"))
def test_should_decode_exact_products_when_blocks_include_normal_subnormal_zero_and_partial(
    second: bool,
) -> None:
    # Given: all code values, independent literal product bits, and the existing 4097-element shape
    spec = next(spec for spec in parameter_specs(_configuration()) if spec.name == _OUTPUT_WEIGHT)
    codes = np.resize(np.arange(_BLOCK_SIZE, dtype=np.uint8), _ELEMENT_COUNT)
    scales = np.ones(_BLOCK_COUNT, dtype=np.float32)
    scales[1] = np.float32(2.0)
    scales[2] = np.asarray([1], dtype=np.uint32).view(np.float32)[0]
    scales[3] = np.float32(0.0)
    codes[3 * _BLOCK_SIZE : 4 * _BLOCK_SIZE] = 0 if second else 127
    scales[5:7] = np.asarray([0x3DCCCCCD, 0x006CE3EE], dtype=np.uint32).view(np.float32)
    scales[-1] = np.float32(0.25)
    codes[-1] = 255
    encoding = BlockwiseMomentEncoding(
        kind="unsigned_second_moment" if second else "signed_first_moment",
        moment_code=codes.reshape(spec.shape),
        moment_scale=scales,
    )

    # When: the diagnostic reads the actual code and scale bytes through independent arithmetic
    observed = metrics._readback_q8(encoding, spec, second=second).reshape(-1)

    # Then: unit blocks reproduce authenticated format words and all other products have exact bits
    table = metrics._readback_codebook(second=second)
    np.testing.assert_array_equal(observed[:_BLOCK_SIZE].view(np.uint32), table.view(np.uint32))
    np.testing.assert_array_equal(observed[4 * _BLOCK_SIZE : 5 * _BLOCK_SIZE], table)
    words = observed.view(np.uint32)
    assert words[_BLOCK_SIZE + (254 if second else 0)] == (
        _SECOND_PENULTIMATE_TWICE if second else _FIRST_ENDPOINT_TWICE
    )
    assert words[2 * _BLOCK_SIZE + 255] == 1
    assert words[2 * _BLOCK_SIZE] == (0 if second else 0x80000001)
    assert words[2 * _BLOCK_SIZE + (1 if second else 64)] == (0 if second else 0x80000000)
    assert not words[3 * _BLOCK_SIZE : 4 * _BLOCK_SIZE].any()
    assert words[[5 * _BLOCK_SIZE + 255, 6 * _BLOCK_SIZE + 255]].tolist() == [
        0x3DCCCCCD,
        0x006CE3EE,
    ]
    if not second:
        # Existing persisted-codec KAT facts, not values obtained from its decoder.
        assert words[[5 * _BLOCK_SIZE + 1, 6 * _BLOCK_SIZE + 120]].tolist() == [
            0xBDC87AE2,
            0x80000279,
        ]
    assert observed[-1] == np.float32(0.25)
    assert observed.shape == (_ELEMENT_COUNT,)


def test_should_refuse_when_host_rounding_is_not_nearest_even() -> None:
    # Given: an isolated process with a complete payload constructed before changing its fenv
    script = "\n".join(
        (
            "import ctypes",
            (
                "from witnesses.pytorch_witnesses.test_pytorch_optimizer_readback "
                "import _payload, _read"
            ),
            "payload = _payload(hybrid=True)",
            "libc = ctypes.CDLL(None)",
            "for mode in (0x0400, 0x0800, 0x0c00):",
            "    assert libc.fesetround(mode) == 0",
            "    try:",
            "        _read(payload, hybrid=True)",
            "    except ValueError as error:",
            "        assert 'RNE and preserved subnormals' in str(error)",
            "    else:",
            "        raise AssertionError('directed rounding became diagnostic evidence')",
        )
    )

    # When: all three directed modes reach the actual diagnostic readback path
    completed = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )

    # Then: unsupported arithmetic is refused without changing this process's ambient controls
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize("hybrid", (False, True), ids=("adamw32", "hybrid"))
def test_should_return_owned_moments_when_complete_payload_is_valid(hybrid: bool) -> None:
    # Given: complete stored moments with nonzero fp32 and q8 values
    payload = _payload(hybrid=hybrid)

    # When: both moment registries are read independently
    first, second = _read(payload, hybrid=hybrid)

    # Then: every role is consumed and mutations of readback cannot change stored input bytes
    for spec in parameter_specs(_configuration()):
        expected = 1.0 if hybrid and spec.kind == "matrix_weight" else 0.25
        np.testing.assert_array_equal(
            first[spec.name], np.full(spec.shape, expected, dtype=np.float32)
        )
        np.testing.assert_array_equal(second[spec.name], first[spec.name])
    name = "output_projection.bias"
    first[name].fill(0.0)
    np.testing.assert_array_equal(
        payload.first_moment[name], np.full((241,), 0.25, dtype=np.float32)
    )


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("missing", id="missing"),
        pytest.param("extra", id="extra"),
        pytest.param("reordered", id="reordered"),
        pytest.param("not-mapping", id="not-mapping"),
    ),
)
def test_should_refuse_when_moment_name_or_order_closure_is_malformed(mutation: str) -> None:
    # Given: an otherwise valid payload with one changed registry closure
    payload = _payload(hybrid=False)
    entries = dict(payload.first_moment)
    if mutation == "missing":
        entries.pop(_OUTPUT_WEIGHT)
    elif mutation == "extra":
        entries["extra"] = np.zeros(1, dtype=np.float32)
    elif mutation == "reordered":
        entries = dict(reversed(tuple(entries.items())))
    replacement = None if mutation == "not-mapping" else entries
    changed = replace(payload, first_moment=cast(Mapping[str, FloatTensor], replacement))

    # When: complete readback checks the names before exposing any moments
    # Then: no partial or reordered registry becomes diagnostic evidence
    with pytest.raises(ValueError, match="names or order"):
        _read(changed)


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("dtype", id="dtype"),
        pytest.param("type", id="type"),
        pytest.param("shape", id="shape"),
        pytest.param("nonfinite", id="nonfinite"),
        pytest.param("negative-second", id="negative-second"),
    ),
)
def test_should_refuse_when_fp32_moment_storage_is_malformed(mutation: str) -> None:
    # Given: a single malformed first or second moment, not a changed expected value
    payload = _payload(hybrid=False)
    assert type(payload) is AdamW32Payload
    value: object = np.ones((241, 17), dtype=np.float32)
    if mutation == "dtype":
        value = np.ones((241, 17), dtype=np.float64)
    elif mutation == "type":
        value = 1.0
    elif mutation == "shape":
        value = np.ones((17, 241), dtype=np.float32)
    elif mutation == "nonfinite":
        value = np.full((241, 17), np.inf, dtype=np.float32)
    elif mutation == "negative-second":
        value = np.full((241, 17), -1.0, dtype=np.float32)
    second = mutation == "negative-second"
    entries = dict(payload.second_moment if second else payload.first_moment)
    entries[_OUTPUT_WEIGHT] = cast(FloatTensor, value)
    changed = replace(
        payload, **({"second_moment": entries} if second else {"first_moment": entries})
    )

    # When: diagnostic materialization reaches the malformed tensor
    # Then: dtype, shape, finiteness and nonnegative-second invariants remain mandatory
    with pytest.raises(ValueError, match=r"fp32 storage|shape or non-finite|nonnegative"):
        _read(changed)


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("tag", id="tag"),
        pytest.param("unknown-variant", id="unknown-variant"),
        pytest.param("eligible-fp32", id="eligible-fp32"),
        pytest.param("ineligible-q8", id="ineligible-q8"),
    ),
)
def test_should_refuse_when_variant_or_storage_kind_is_inconsistent(mutation: str) -> None:
    # Given: a valid Hybrid payload whose declared variant or one role's storage is changed
    payload = _payload(hybrid=True)
    assert type(payload) is HybridBlockwiseAdamW8bitPayload
    variant: OptimizerVariant = "hybrid_blockwise_adamw8bit"
    if mutation in ("tag", "unknown-variant"):
        variant = "adamw32" if mutation == "tag" else cast(OptimizerVariant, "unknown")
    else:
        entries = dict(payload.first_moment)
        if mutation == "eligible-fp32":
            entries[_OUTPUT_WEIGHT] = np.ones((241, 17), dtype=np.float32)
        else:
            entries["output_projection.bias"] = entries[_OUTPUT_WEIGHT]
        payload = replace(payload, first_moment=entries)

    # When: the reader checks the selected variant and matrix-only eligibility
    # Then: malformed storage cannot be silently widened or substituted
    with pytest.raises(ValueError, match=r"variant|requires q8|requires fp32"):
        metrics.independent_moment_registries(
            configuration=_configuration(), optimizer_variant=variant, payload=payload
        )


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param("kind", id="kind"),
        pytest.param("shape", id="shape"),
        pytest.param("scale-count", id="scale-count"),
        pytest.param("scale-dtype", id="scale-dtype"),
        pytest.param("scale-sign", id="scale-sign"),
        pytest.param("scale-nonfinite", id="scale-nonfinite"),
    ),
)
def test_should_refuse_when_q8_metadata_is_malformed(mutation: str) -> None:
    # Given: a stored-format object corrupted after its initial valid construction
    payload = _payload(hybrid=True)
    encoding = cast(BlockwiseMomentEncoding, payload.first_moment[_OUTPUT_WEIGHT])
    if mutation == "kind":
        object.__setattr__(encoding, "kind", "unsigned_second_moment")
    elif mutation == "shape":
        object.__setattr__(encoding, "moment_code", encoding.moment_code.reshape(1, _ELEMENT_COUNT))
    else:
        scales = encoding.moment_scale.copy()
        if mutation == "scale-count":
            scales = scales[:-1]
        elif mutation == "scale-dtype":
            object.__setattr__(encoding, "moment_scale", scales.astype(np.float64))
        elif mutation == "scale-sign":
            scales[0] = -1.0
        elif mutation == "scale-nonfinite":
            scales[0] = np.inf
        if mutation != "scale-dtype":
            object.__setattr__(encoding, "moment_scale", scales)

    # When: readback reuses stored-format validation before independent multiplication
    # Then: no malformed scale, shape or moment-kind reaches numerical evidence
    with pytest.raises(ValueError, match=r"kind or shape|moment_scale"):
        _read(payload, hybrid=True)


@pytest.mark.parametrize("second", (False, True), ids=("signed", "unsigned"))
def test_should_refuse_when_shared_codebook_data_fails_independent_identity(
    monkeypatch: pytest.MonkeyPatch,
    second: bool,
) -> None:
    # Given: one changed table word while the independently pinned format digest is unchanged
    binding = (
        "UNSIGNED_SECOND_MOMENT_CODEBOOK_WORD_HEX"
        if second
        else "SIGNED_FIRST_MOMENT_CODEBOOK_WORD_HEX"
    )
    words = getattr(metrics, binding).split()
    words[0] = "00000001"
    monkeypatch.setattr(metrics, binding, " ".join(words))

    # When: this actual moment kind is decoded through the diagnostic reader
    # Then: shared table corruption cannot silently contaminate independent testimony
    with pytest.raises(ValueError, match="codebook payload identity"):
        _read(_payload(hybrid=True), hybrid=True)
