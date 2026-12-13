"""Observe native dtype storage and the selected device without inferring instruction use."""

from dataclasses import dataclass

import torch


class TargetUnavailableError(RuntimeError):
    """The selected runtime explicitly reports an absent device or target property."""


@dataclass(frozen=True, slots=True)
class StorageObservation:
    dtype: str
    expected_words: tuple[int, ...]
    observed_words: tuple[int, ...]

    @property
    def matches(self) -> bool:
        return self.observed_words == self.expected_words


@dataclass(frozen=True, slots=True)
class DeviceObservation:
    device: str
    target_api: str
    target_value: str
    storage: tuple[StorageObservation, ...]


def target_property(device: torch.device) -> tuple[str, str]:
    if device.type == "cpu":
        api = "torch.backends.cpu.get_cpu_capability"
        value: object = torch.backends.cpu.get_cpu_capability()
    else:
        api = "torch.cuda.get_device_properties.gcnArchName"
        value = getattr(torch.cuda.get_device_properties(device), "gcnArchName", None)
    if not isinstance(value, str) or not value.strip():
        raise TargetUnavailableError(f"{api} did not identify the executing device")
    return api, value


def _storage_observation(
    anchor: torch.Tensor,
    dtype: torch.dtype,
    word_dtype: torch.dtype,
    name: str,
    expected_words: tuple[int, ...],
) -> StorageObservation:
    # Both signs and fractions are intentional: a zero-filled buffer cannot pass.
    left = anchor.new_tensor([1.5, -1.0], dtype=dtype)
    right = anchor.new_tensor([-0.75, 0.25], dtype=dtype)
    result = torch.add(left, right)
    if result.device != anchor.device or result.dtype != dtype or result.shape != left.shape:
        raise RuntimeError("dtype observation left its selected device, storage type or shape")
    # A blocking host copy completes the device work and preserves its stored bits.
    words = tuple(result.cpu().view(word_dtype).tolist())
    return StorageObservation(name, expected_words, words)


def observe_device(device: torch.device) -> DeviceObservation:
    """Execute the same two signed storage witnesses on CPU or the selected ROCm device."""
    if device.type != "cpu" and not (
        device.type == "cuda" and device.index is not None and torch.version.hip
    ):
        raise ValueError("capability evidence requires an explicit CPU or ROCm device")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise TargetUnavailableError(
            "the selected ROCm device is not visible to this PyTorch process"
        )
    with torch.inference_mode():
        anchor = torch.empty(0, dtype=torch.float32, device=device)
        if anchor.device != device:
            raise RuntimeError("capability observation did not allocate on the selected device")
        storage = (
            _storage_observation(anchor, torch.bfloat16, torch.uint16, "bf16", (0x3F40, 0xBF40)),
            _storage_observation(
                anchor, torch.float32, torch.uint32, "fp32", (0x3F400000, 0xBF400000)
            ),
        )
        api, value = target_property(anchor.device)
    return DeviceObservation(str(anchor.device), api, value, storage)
