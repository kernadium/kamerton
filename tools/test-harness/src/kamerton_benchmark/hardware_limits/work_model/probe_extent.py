"""Configuration-derived allocation admission for the two native producers.

The combined admission deliberately does not assume GPU memory is independent
of host RAM. Reported role extents remain separate; vendor workspace is unknown
and the existing live-memory floor remains reserved.
"""

from dataclasses import dataclass
from typing import Literal

from ..errors import ConfigurationError
from .model_types import extent, total


@dataclass(frozen=True, slots=True)
class ProbeExtent:
    host_compute_bytes: int
    device_compute_bytes: int
    host_copy_bytes: int
    device_copy_bytes: int

    @property
    def unified_admission_bytes(self) -> int:
        return max(
            total((self.host_compute_bytes, self.device_compute_bytes)),
            total((self.host_copy_bytes, self.device_copy_bytes)),
        )


def native_probe_extent(target: Literal["cpu", "gpu"], arguments: tuple[str, ...]) -> ProbeExtent:
    if len(arguments) % 2:
        raise ConfigurationError("native probe options must be exact --name/value pairs")
    options = dict(zip(arguments[::2], arguments[1::2], strict=True))
    if len(options) * 2 != len(arguments):
        raise ConfigurationError("native probe option repeated")
    operand = options.get("--operand-format", "fp32")
    output = options.get("--output-format", "fp32")
    if operand not in {"fp32", "bf16"} or output not in {"fp32", "bf16"}:
        raise ConfigurationError("native allocation extent requires actual FP32/BF16 formats")
    if target not in {"cpu", "gpu"}:
        raise ConfigurationError("native allocation extent requires CPU or GPU")
    names = (
        ("--matrix-rows", "--matrix-contraction", "--matrix-columns", "--buffer-bytes")
        if target == "cpu"
        else ("--compute-rows", "--compute-contraction", "--compute-columns", "--bandwidth-bytes")
    )
    # contract: native ROCm command_line.cpp defaults, checked by the cross-language fixture.
    defaults = (None, None, None, None) if target == "cpu" else (4096, 4096, 4096, 268_435_456)
    values = []
    for name, default in zip(names, defaults, strict=True):
        text = options.get(name, str(default))
        if not text.isascii() or not text.isdecimal() or extent(int(text)) == 0:
            raise ConfigurationError(f"native allocation extent missing or invalid: {name}")
        values.append(int(text))
    rows, contraction, columns, buffer = values
    operands = total(
        (
            extent(rows, contraction, 2 if operand == "bf16" else 4),
            extent(contraction, columns, 2 if operand == "bf16" else 4),
        )
    )
    result = extent(rows, columns, 2 if output == "bf16" else 4)
    copy = extent(2, buffer)
    if target == "cpu":
        if output != "fp32":
            raise ConfigurationError("CPU native producer always stores FP32 output")
        return ProbeExtent(total((operands, extent(2, result))), 0, copy, 0)
    # Expected + poison + complete readback coexist. Operand initialization is
    # sequential; using both operands here is a conservative admission upper extent.
    return ProbeExtent(total((operands, extent(3, result))), total((operands, result)), copy, copy)
