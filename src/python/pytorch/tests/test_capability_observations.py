import struct

import pytest
import torch

from kamerton_pytorch.capability.observations import observe_device


def test_should_retain_actual_storage_words_and_runtime_target_on_cpu() -> None:
    # Given: independently encoded exact dyadic results; BF16 retains their upper words.
    fp32 = struct.unpack("<II", struct.pack("<ff", 0.75, -0.75))
    # When: the executing PyTorch runtime performs and reads back both additions.
    observed = observe_device(torch.device("cpu"))
    # Then: the evidence is about this device, not a compiler flag or a catalogue entry.
    assert observed.device == "cpu"
    assert observed.target_api == "torch.backends.cpu.get_cpu_capability"
    assert observed.target_value == torch.backends.cpu.get_cpu_capability() != ""
    assert tuple(row.dtype for row in observed.storage) == ("bf16", "fp32")
    bf16_row, fp32_row = observed.storage
    assert bf16_row.matches and bf16_row.observed_words == tuple(word >> 16 for word in fp32)
    assert fp32_row.matches and fp32_row.observed_words == fp32


def test_should_retain_a_wrong_word_as_a_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given: a planted result that has the right dtype, shape and device but wrong bytes.
    monkeypatch.setattr(torch, "add", torch.sub)
    # When: the ordinary observer reads back that tensor.
    observed = observe_device(torch.device("cpu"))
    # Then: it retains the actual mismatch; it cannot turn an allocation into a successful proof.
    assert all(not row.matches for row in observed.storage)


def test_should_refuse_a_result_substituted_onto_another_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the arithmetic returns a metadata-only tensor instead of real CPU storage.
    monkeypatch.setattr(torch, "add", lambda left, _right: torch.empty_like(left, device="meta"))
    # When: the observer checks the result before trying to read its words.
    # Then: it refuses the substitution rather than claiming CPU execution.
    with pytest.raises(RuntimeError, match="left its selected device"):
        observe_device(torch.device("cpu"))


def test_should_refuse_a_missing_runtime_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given: the backend cannot supply its CPU dispatch token.
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "")
    # When: both arithmetic witnesses run but the runtime is not identified.
    # Then: neither a constant CPU label nor an ISA guessed from the host can stand in.
    with pytest.raises(RuntimeError, match="did not identify"):
        observe_device(torch.device("cpu"))
