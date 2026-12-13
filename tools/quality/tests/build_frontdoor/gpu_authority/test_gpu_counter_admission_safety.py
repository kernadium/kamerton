"""CPU-only controls for pre-publication lock release and mid-admission turn/cancel loss."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from kamerton_build import gpu_authority, gpu_queue, gpu_slots
from kamerton_build.gpu_authority import DECLARED, GpuAuthority, Job

from tools.quality.tests.build_frontdoor.gpu_authority_support import (
    PATIENCE_SECONDS,
    POLL_SECONDS,
    shared_lock,
    wait_until,
)

pytestmark = pytest.mark.timing

_MAX_TWO = 2
_FLOOR_BYTES = 1024
_SETTLE_SECONDS = 0.15


def test_should_release_locks_immediately_when_shared_slot_publication_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a shared lock whose slot-1.meta is a directory, forcing pre-publication failure.
    lock = shared_lock(tmp_path)
    slots_dir, _ = gpu_slots.slot_directories(lock)
    slots_dir.mkdir(parents=True)
    meta_dir = slots_dir / "slot-1.meta"
    meta_dir.mkdir()
    config = gpu_slots.SharedAdmissionConfig(
        max_slots=_MAX_TWO,
        read_available=lambda: _FLOOR_BYTES,
        reserve_bytes=lambda: 1,
    )
    authority = GpuAuthority(
        lock,
        poll_seconds=POLL_SECONDS,
        max_slots=_MAX_TWO,
        memory_reserve_bytes=lambda: 1,
        read_mem_available_bytes=lambda: _FLOOR_BYTES,
    )

    def assert_exclusive_succeeds_immediately() -> None:
        assert gpu_slots.lock_hold_mode(lock) == "free"
        assert not gpu_slots._probe_locked_slot(slots_dir / "slot-1.lock")
        with authority.held(Job(DECLARED, "exclusive-after-error", "cmd", exclusive=True)) as lease:
            lease.exit_status = 0
            assert lease.mode == "exclusive" and lease.slot is None
        assert gpu_slots.lock_hold_mode(lock) == "free"

    # When: slot metadata publication raises IsADirectoryError before any SlotClaim exists.
    with pytest.raises(IsADirectoryError):
        gpu_slots.try_claim_shared_slot(lock, config, {"job": "meta-dir"})
    # Then: both GPU and slot locks are closed immediately in-process without GC.
    assert_exclusive_succeeds_immediately()

    # And: an error clearing or marking slot-*.overlapped cleans up metadata and both locks too.
    meta_dir.rmdir()
    ov1_dir = slots_dir / "slot-1.overlapped"
    ov1_dir.mkdir()
    with pytest.raises(IsADirectoryError):
        gpu_slots.try_claim_shared_slot(lock, config, {"job": "ov1-dir"})
    assert not (slots_dir / "slot-1.meta").exists()
    assert_exclusive_succeeds_immediately()

    # And: overlap-marker error for slot 2 closes slot 2's locks without disturbing live slot 1.
    ov1_dir.rmdir()
    claim1, reason1 = gpu_slots.try_claim_shared_slot(lock, config, {"job": "live-1"})
    assert claim1 is not None and reason1 is None and claim1.slot == 1
    ov2_dir = slots_dir / "slot-2.overlapped"
    ov2_dir.mkdir()
    try:
        with pytest.raises(IsADirectoryError):
            gpu_slots.try_claim_shared_slot(lock, config, {"job": "ov2-dir"})
        assert not gpu_slots._probe_locked_slot(slots_dir / "slot-2.lock")
        assert not (slots_dir / "slot-2.meta").exists()
        assert gpu_slots._probe_locked_slot(slots_dir / "slot-1.lock")
        assert gpu_slots.lock_hold_mode(lock) == "shared"
    finally:
        gpu_slots.release_shared_slot(lock, claim1)
    ov2_dir.rmdir()
    assert_exclusive_succeeds_immediately()

    # And: an exception inside GpuAuthority.held before yield releases both shared descriptors.
    def fail_holding(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("injected queue holding failure")

    monkeypatch.setattr(gpu_queue.GpuQueue, "holding", fail_holding)
    with (
        pytest.raises(RuntimeError, match="injected queue holding failure"),
        authority.held(Job(DECLARED, "pre-yield-fail", "cmd")),
    ):
        pass
    monkeypatch.undo()
    assert_exclusive_succeeds_immediately()


def test_should_release_and_retry_or_cancel_when_turn_is_lost_during_memory_read(
    tmp_path: Path,
) -> None:
    # Given: a temporary lock where turn flips False inside read_available while memory is OK.
    lock = shared_lock(tmp_path)
    slots_dir, priority_dir = gpu_slots.slot_directories(lock)
    excl_ready, excl_flipped, excl_entered = [True], [False], threading.Event()

    def flip_once(ready: list[bool], flipped: list[bool]) -> int:
        if not flipped[0]:
            flipped[0] = True
            ready[0] = False
        return _FLOOR_BYTES

    excl_auth = GpuAuthority(
        lock,
        poll_seconds=POLL_SECONDS,
        max_slots=_MAX_TWO,
        memory_reserve_bytes=lambda: _FLOOR_BYTES,
        read_mem_available_bytes=lambda: flip_once(excl_ready, excl_flipped),
    )

    def run_excl() -> None:
        with excl_auth._lock_claimed(lambda: excl_ready[0], post_exclusive_marker=True):
            excl_entered.set()

    # When: _lock_claimed loses its turn during the memory read, then regains it.
    t_excl = threading.Thread(target=run_excl, daemon=True)
    t_excl.start()
    wait_until(lambda: excl_flipped[0])
    time.sleep(_SETTLE_SECONDS)
    assert not excl_entered.is_set()
    assert gpu_slots.lock_hold_mode(lock) == "free"
    assert not gpu_slots.has_live_exclusive_marker(priority_dir)
    excl_ready[0] = True
    t_excl.join(timeout=PATIENCE_SECONDS)
    assert excl_entered.is_set() and gpu_slots.lock_hold_mode(lock) == "free"

    # And When: _shared_claimed loses its turn during the memory read, then regains it.
    sh_ready, sh_flipped, sh_done = [True], [False], threading.Event()
    sh_auth = GpuAuthority(
        lock,
        poll_seconds=POLL_SECONDS,
        max_slots=_MAX_TWO,
        memory_reserve_bytes=lambda: _FLOOR_BYTES,
        read_mem_available_bytes=lambda: flip_once(sh_ready, sh_flipped),
    )

    def run_sh() -> None:
        claim = sh_auth._shared_claimed(
            lambda: sh_ready[0], gpu_queue.JobRecord.new("sh", "cmd", 0)
        )
        sh_done.set()
        gpu_slots.release_shared_slot(lock, claim)

    t_sh = threading.Thread(target=run_sh, daemon=True)
    t_sh.start()
    wait_until(lambda: sh_flipped[0])
    time.sleep(_SETTLE_SECONDS)
    assert not sh_done.is_set() and gpu_slots.lock_hold_mode(lock) == "free"
    assert not gpu_slots._probe_locked_slot(slots_dir / "slot-1.lock")
    sh_ready[0] = True
    t_sh.join(timeout=PATIENCE_SECONDS)
    assert sh_done.is_set() and gpu_slots.lock_hold_mode(lock) == "free"

    # Then: cancel inside read_available raises GpuWaitCancelledError without leaking locks.
    for is_exclusive in (True, False):
        cancel = threading.Event()

        def trigger_cancel(event: threading.Event = cancel) -> int:
            event.set()
            return _FLOOR_BYTES

        cancel_auth = GpuAuthority(
            lock,
            poll_seconds=POLL_SECONDS,
            max_slots=_MAX_TWO,
            memory_reserve_bytes=lambda: _FLOOR_BYTES,
            read_mem_available_bytes=trigger_cancel,
        )
        with (
            pytest.raises(gpu_authority.GpuWaitCancelledError),
            cancel_auth.held(
                Job(DECLARED, "cancel-mid", "cmd", exclusive=is_exclusive), cancel=cancel
            ),
        ):
            pass
        assert gpu_slots.lock_hold_mode(lock) == "free"
        assert not gpu_slots._probe_locked_slot(slots_dir / "slot-1.lock")
        assert not gpu_slots.has_live_exclusive_marker(priority_dir)


def test_should_not_mark_active_peer_overlapped_when_tentative_claim_loses_turn(
    tmp_path: Path,
) -> None:
    # Given: a two-slot lock where peer A holds slot 1 and tentative B loses turn during admission.
    lock = shared_lock(tmp_path)
    slots_dir, _ = gpu_slots.slot_directories(lock)
    auth_ok = GpuAuthority(
        lock,
        poll_seconds=POLL_SECONDS,
        max_slots=_MAX_TWO,
        memory_reserve_bytes=lambda: _FLOOR_BYTES,
        read_mem_available_bytes=lambda: _FLOOR_BYTES,
    )

    def attempt_tentative_b() -> None:
        ready_b = [True]

        def flip_and_allow() -> int:
            ready_b[0] = False
            return _FLOOR_BYTES

        cfg = gpu_slots.SharedAdmissionConfig(
            max_slots=_MAX_TWO,
            read_available=flip_and_allow,
            reserve_bytes=lambda: _FLOOR_BYTES,
            may_attempt=lambda: ready_b[0],
        )
        assert gpu_slots.try_claim_shared_slot(lock, cfg, {"job": "tentative-b"}) == (
            None,
            "turn_lost",
        )
        cancel = threading.Event()

        def cancel_and_allow() -> int:
            cancel.set()
            return _FLOOR_BYTES

        cancel_auth = GpuAuthority(
            lock,
            poll_seconds=POLL_SECONDS,
            max_slots=_MAX_TWO,
            memory_reserve_bytes=lambda: _FLOOR_BYTES,
            read_mem_available_bytes=cancel_and_allow,
        )
        with (
            pytest.raises(gpu_authority.GpuWaitCancelledError),
            cancel_auth.held(Job(DECLARED, "cancelled-b", "cmd"), cancel=cancel),
        ):
            pass

    # When: A holds slot 1 alone while tentative B loses its turn and cancelled B aborts mid-claim.
    with auth_ok.held(Job(DECLARED, "peer-a", "cmd-a")) as lease_a:
        assert lease_a.mode == "shared" and lease_a.slot == 1
        attempt_tentative_b()
        assert not (slots_dir / "slot-1.overlapped").exists()
        assert not gpu_slots._probe_locked_slot(slots_dir / "slot-2.lock")
        lease_a.exit_status = 0
    # Then: A finishes with overlapped=False because B never received a claim or started.
    assert lease_a.overlapped is False and gpu_slots.lock_hold_mode(lock) == "free"

    # And When: A2 first genuinely overlaps peer C, then tentative/cancelled B arrives and aborts.
    with auth_ok.held(Job(DECLARED, "peer-a2", "cmd-a2")) as lease_a2:
        with auth_ok.held(Job(DECLARED, "peer-c", "cmd-c")) as lease_c:
            assert lease_c.slot == _MAX_TWO
            lease_c.exit_status = 0
        assert lease_c.overlapped is True
        attempt_tentative_b()
        assert (slots_dir / "slot-1.overlapped").exists()
        lease_a2.exit_status = 0
    # And Then: A2 preserves its genuine earlier overlap with C and releases cleanly.
    assert lease_a2.overlapped is True and gpu_slots.lock_hold_mode(lock) == "free"
