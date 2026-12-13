"""Real cache consumer fault seams leave only the exact failure report, never partial outputs."""

import json
import os
from pathlib import Path
from typing import Never

import pytest

from kamerton_triton.kernels import KernelError, KernelErrorCode
from kamerton_triton.runner.graph import ordinary_cache_consumer
from kamerton_triton.runner.graph._cache_producer import cache_producer
from tests.runner.ordinary.cache.ordinary_cache_test_support import cache_consumer_document


@pytest.mark.parametrize(
    "seam",
    ("cache_producer", "restore_cache_records", "backward"),
    ids=("producer", "restore", "backward"),
)
def should_reach_real_consumer_faults_and_publish_only_failure_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seam: str
) -> None:
    # Given: an admitted cache consumer with a real execution seam replaced by a fault.
    request = cache_consumer_document(tmp_path, monkeypatch)
    calls: list[str] = []

    def fail(*_arguments: object, **_keywords: object) -> Never:
        calls.append(seam)
        raise KernelError(KernelErrorCode.NONFINITE, "injected cache fault")

    if seam == "cache_producer":
        monkeypatch.setattr(type(cache_producer), "read", fail)
    else:
        monkeypatch.setattr(ordinary_cache_consumer, seam, fail)
    # When: the consumer reaches that seam.
    result = ordinary_cache_consumer.execute_cache_consumer(
        json.dumps(request).encode(), tmp_path, tmp_path / "consumer/report.json"
    )
    # Then: the native error publishes only its failure report.
    assert calls == [seam]
    assert result.exit_code == 3 and result.outputs == ()
    assert [path.name for path in (tmp_path / "consumer").iterdir()] == ["report.json"]
    assert json.loads((tmp_path / "consumer/report.json").read_bytes())["exit_code"] == 3


def should_rollback_a_partially_linked_cache_consumer_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a publication whose second artifact link fails.
    request = cache_consumer_document(tmp_path, monkeypatch)
    original = os.link
    linked: list[str] = []

    def fail_second_link(
        source: Path, destination: str, *, dst_dir_fd: int, follow_symlinks: bool
    ) -> None:
        linked.append(destination)
        if len(linked) == 2:
            raise OSError("injected second artifact link fault")
        original(source, destination, dst_dir_fd=dst_dir_fd, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os, "link", fail_second_link)
    # When: the admitted operation publishes its artifacts.
    result = ordinary_cache_consumer.execute_cache_consumer(
        json.dumps(request).encode(), tmp_path, tmp_path / "consumer/report.json"
    )
    # Then: rollback removes the first artifact and retains only the error report.
    assert linked == ["backward_output.tpk", "gradient_snapshot.tpk", "report.json"]
    assert result.exit_code == 4 and result.outputs == ()
    assert [path.name for path in (tmp_path / "consumer").iterdir()] == ["report.json"]


def should_preserve_existing_dump_destination_and_publish_only_the_failure_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a valid dump request with an existing immutable destination.
    request = cache_consumer_document(tmp_path, monkeypatch, verb="dump-activations")
    (tmp_path / "consumer").mkdir()
    cache_path = tmp_path / "consumer/activation_cache.tpk"
    cache_path.write_bytes(b"original destination")
    # When: create-once publication reaches the exact collision.
    result = ordinary_cache_consumer.execute_cache_consumer(
        json.dumps(request).encode(), tmp_path, tmp_path / "consumer/report.json"
    )
    # Then: the preexisting bytes survive and no success artifact is declared.
    assert result.exit_code == 4 and result.outputs == ()
    assert cache_path.read_bytes() == b"original destination"
    assert {path.name for path in (tmp_path / "consumer").iterdir()} == {
        "report.json",
        "activation_cache.tpk",
    }
