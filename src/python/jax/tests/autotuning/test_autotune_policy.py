"""Given/When/Then HOST controls for tuning-on admission and trusted namespaces."""

import hashlib
import os
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path

import pytest

from kamerton_jax._internal import autotune_policy as policy


class WhenTuningOverridesAreAdmitted:
    def should_refuse_uninspectable_indirect_flags(self) -> None:
        # Given: flags are hidden behind an indirect input rather than explicit options
        # When: the environment is admitted
        # Then: no uninspected file can bypass the tuning-off admission check
        with pytest.raises(ValueError, match="inspectable"):
            policy.require_tuning_on({"XLA_FLAGS": "/foreign/flags"})

    @pytest.mark.parametrize(
        "flags",
        (
            "--xla_gpu_autotune_level=0",
            "--xla_gpu_autotune_level 0",
            "--xla_gpu_autotune_level=00 --xla_gpu_autotune_level=4",
            "--xla_gpu_deterministic_ops",
            "--xla_gpu_deterministic_ops=1",
            "--xla_gpu_exclude_nondeterministic_ops=true",
            "--xla_gpu_experimental_enable_fusion_autotuner=false",
            "--noxla_gpu_experimental_enable_fusion_autotuner",
        ),
        ids=(
            "zero",
            "split-zero",
            "repeated-zero",
            "deterministic",
            "deterministic-one",
            "exclude-nondeterministic",
            "fusion-false",
            "negated-fusion",
        ),
    )
    def should_refuse_each_verified_disabling_override(self, flags: str) -> None:
        # Given: a caller requests a source-verified tuning-off setting
        # When: admission examines the source-verified option
        # Then: it refuses instead of silently rewriting it
        with pytest.raises(ValueError, match="cannot be disabled"):
            policy.require_tuning_on({"XLA_FLAGS": flags})

    @pytest.mark.parametrize(
        "flags",
        (
            "",
            "--xla_gpu_autotune_level=4",
            "--xla_gpu_deterministic_ops=false --noxla_gpu_exclude_nondeterministic_ops",
            "--xla_gpu_gemm_rewrite_size_threshold=100 --future_xla_flag=value",
            "--xla_gpu_experimental_autotune_cache_mode=update",
        ),
        ids=("defaults", "positive-level", "explicit-allowed-booleans", "unrelated", "update"),
    )
    def should_preserve_defaults_and_unrelated_options(self, flags: str) -> None:
        # Given: default tuning or an unrelated compiler option and allocation guards
        environment = {"XLA_FLAGS": flags, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
        before = dict(environment)
        # When: the policy checks the environment
        policy.require_tuning_on(environment)
        # Then: no option, numerical threshold or preallocation guard was rewritten
        assert environment == before

    @pytest.mark.parametrize(
        "flags",
        (
            "--xla_gpu_per_fusion_autotune_cache_dir=/foreign",
            "--xla_gpu_load_autotune_results_from=/foreign",
            "--xla_gpu_dump_autotune_results_to=/foreign",
            "--xla_gpu_experimental_autotune_cache_mode=read",
        ),
        ids=("redirect", "load-foreign", "dump-foreign", "read-only"),
    )
    def should_distinguish_cache_context_conflicts_from_disabling(self, flags: str) -> None:
        # Given: another directory/mode bypasses identity-scoped choice storage
        # When: admission examines the conflicting option
        # Then: the error identifies cache policy rather than asserting tuning is off
        with pytest.raises(ValueError, match="cache context owns") as captured:
            policy.require_tuning_on({"XLA_FLAGS": flags})
        assert "cannot be disabled" not in str(captured.value)


class WhenAChoiceNamespaceIsSelected:
    def should_reuse_exact_context_without_rewriting_or_deleting_choices(
        self, tmp_path: Path
    ) -> None:
        # Given: an authenticated context with an existing native choice entry
        context = {"device": "uuid-a", "driver": "build-a", "compiler": "sha-a"}
        namespace = policy.select_namespace(tmp_path / "cache", context)
        choice = namespace / policy.CHOICE_CACHE / "fusion.textproto"
        choice.write_bytes(b"actual-choice-bytes")
        before = (namespace / "context.json").stat().st_mtime_ns
        # When: a later process selects exactly the same context
        selected = policy.select_namespace(tmp_path / "cache", context)
        # Then: identity, immutable context and saved choices remain exact
        assert selected == namespace
        assert (namespace / "context.json").stat().st_mtime_ns == before
        assert policy.choice_inventory(namespace) == {
            f"{policy.CHOICE_CACHE}/fusion.textproto": hashlib.sha256(
                choice.read_bytes()
            ).hexdigest()
        }

    @pytest.mark.parametrize(
        "changed", ("device", "driver", "compiler"), ids=("device", "driver", "compiler")
    )
    def should_partition_each_identity_change_and_retain_old_namespaces(
        self, tmp_path: Path, changed: str
    ) -> None:
        # Given: an existing cache and one device, driver or compiler replacement
        context = {"device": "a", "driver": "a", "compiler": "a"}
        old = policy.select_namespace(tmp_path / "cache", context)
        # When: the changed identity is admitted
        new = policy.select_namespace(tmp_path / "cache", {**context, changed: "b"})
        # Then: new choices cannot reuse stale context, which remains recoverable
        assert new != old
        assert old.is_dir() and new.is_dir()

    @pytest.mark.parametrize(
        ("planted", "expected_message"),
        (
            ("context", "JAX tuning cache context differs from its identity"),
            ("symlink", "JAX tuning cache is not trusted owner-only writable storage"),
            ("writable", "JAX tuning cache is not trusted owner-only writable storage"),
            ("foreign", "JAX tuning cache is not trusted owner-only writable storage"),
        ),
        ids=("tampered-context", "symlink", "writable", "foreign-owner"),
    )
    def should_refuse_planted_untrusted_context_or_entry(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        planted: str,
        expected_message: str,
    ) -> None:
        # Given: a namespace whose immutable record or storage trust was violated
        root, context = tmp_path / "cache", {"device": "a"}
        namespace = policy.select_namespace(root, context)
        if planted == "context":
            (namespace / "context.json").write_bytes(b"{}")
        elif planted == "symlink":
            (namespace / "linked").symlink_to(tmp_path)
        elif planted == "writable":
            namespace.chmod(0o777)
        else:
            monkeypatch.setattr(os, "geteuid", lambda: -1)
        # When: the same context is selected again
        # Then: no planted cache is admitted or silently repaired
        with pytest.raises(OSError, match=expected_message):
            policy.select_namespace(root, context)

    def should_reject_relative_or_symlinked_roots_and_exclude_executables(
        self, tmp_path: Path
    ) -> None:
        # Given: a foreign symlink root and a separate ordinary executable cache
        link = tmp_path / "link"
        link.symlink_to(tmp_path, target_is_directory=True)
        # When: either unsafe root is selected
        # Then: neither can become persistent code/choice storage
        for root, expected_message in (
            (Path("relative"), "JAX tuning cache requires an absolute root"),
            (link / "cache", "JAX tuning cache path contains a symlink"),
        ):
            with pytest.raises(OSError, match=expected_message):
                policy.select_namespace(root, {"device": "a"})
        namespace = policy.select_namespace(tmp_path / "cache", {"device": "a"})
        (namespace / "program-cache").write_bytes(b"executable-not-a-choice")
        assert policy.choice_inventory(namespace) == {}


class WhenConcurrentProcessesShareAChoiceNamespace:
    def should_publish_exact_context_without_error_when_writers_race_on_write_once(
        self, tmp_path: Path
    ) -> None:
        # Given: concurrent writers racing to publish the exact same immutable context payload
        root = tmp_path / "cache"
        context = {"device": "uuid-race", "driver": "build-race", "compiler": "sha-race"}
        payload = policy.context_bytes(context)
        worker_count = 8

        # When: eight threads simultaneously invoke select_namespace and write_once
        for round_index in range(10):
            round_root = root / f"round-{round_index}"
            barrier = threading.Barrier(worker_count)

            def _select(target_root: Path = round_root, gate: threading.Barrier = barrier) -> Path:
                gate.wait(timeout=10.0)
                return policy.select_namespace(target_root, context)

            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                namespaces = list(pool.map(lambda _i: _select(), range(worker_count)))

            # Then: all writers agree on one complete context file with no leftover temp files
            namespace = namespaces[0]
            assert all(selected == namespace for selected in namespaces)
            context_file = namespace / "context.json"
            assert context_file.read_bytes() == payload
            assert stat.S_IMODE(context_file.lstat().st_mode) == 0o600
            assert not [entry for entry in namespace.iterdir() if entry.name.startswith(".tmp_")]

        # And a later conflicting payload is still refused without overwriting the published bytes
        target_context = namespaces[0] / "context.json"
        with pytest.raises(OSError, match="JAX tuning cache context differs from its identity"):
            policy.write_once(target_context, b'{"tampered":true}')
        assert target_context.read_bytes() == payload

    def should_tolerate_transient_and_vanishing_scratch_files_when_walking_concurrent_cache(
        self, tmp_path: Path
    ) -> None:
        # Given: a trusted namespace with one published choice entry and concurrent scratch churn
        root, context = tmp_path / "cache", {"device": "uuid-walk"}
        namespace = policy.select_namespace(root, context)
        choice_root = namespace / policy.CHOICE_CACHE
        published = choice_root / "fusion.textproto"
        published.write_bytes(b"published-choice-bytes")
        (namespace / ".tmp_stage_entry").write_bytes(b"staging")
        (choice_root / ".tmp.xla_entry").write_bytes(b"staging")
        (choice_root / "pending.tmp").write_bytes(b"staging")
        (choice_root / "tmp").mkdir()
        (choice_root / "tmp" / "scratch").write_bytes(b"staging")
        stop = threading.Event()
        writer_errors: list[BaseException] = []

        def _churn_scratch() -> None:
            counter = 0
            try:
                while not stop.is_set():
                    temp_a = namespace / f".tmp_worker_{counter}"
                    temp_b = choice_root / f"ephemeral_{counter}"
                    temp_a.write_bytes(b"transient")
                    temp_b.write_bytes(b"ephemeral")
                    with suppress(FileNotFoundError):
                        temp_a.unlink()
                    with suppress(FileNotFoundError):
                        temp_b.unlink()
                    counter += 1
            except BaseException as error:
                writer_errors.append(error)

        # When: select_namespace and choice_inventory repeatedly walk during live scratch churn
        churner = threading.Thread(target=_churn_scratch, daemon=True)
        churner.start()
        try:
            inventories = [
                (
                    policy.select_namespace(root, context),
                    policy.choice_inventory(namespace),
                )
                for _ in range(30)
            ]
        finally:
            stop.set()
            churner.join(timeout=10.0)

        # Then: no walk failed, transient entries were excluded, and symlinks remain refused
        expected_key = f"{policy.CHOICE_CACHE}/fusion.textproto"
        expected_digest = hashlib.sha256(b"published-choice-bytes").hexdigest()
        assert not writer_errors
        assert all(selected == namespace for selected, _ in inventories)
        assert all(inv.get(expected_key) == expected_digest for _, inv in inventories)
        assert all(
            not any(
                part.startswith((".tmp_", ".tmp.")) or part.endswith(".tmp") or part == "tmp"
                for key in inv
                for part in Path(key).parts
            )
            for _, inv in inventories
        )
        (namespace / "linked").symlink_to(tmp_path)
        with pytest.raises(
            OSError, match="JAX tuning cache is not trusted owner-only writable storage"
        ):
            policy.select_namespace(root, context)

    def should_retry_choice_digest_once_when_regular_entry_is_atomically_replaced(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one published choice file whose first digest observes a concurrent atomic replace
        root, context = tmp_path / "cache", {"device": "uuid-replace"}
        namespace = policy.select_namespace(root, context)
        choice = namespace / policy.CHOICE_CACHE / "fusion.textproto"
        choice.write_bytes(b"replaced-choice-bytes")
        real_digest = policy.file_digest
        calls = 0

        def _flaky_once(path: Path) -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError(f"tuning identity file changed or is not regular: {path}")
            return real_digest(path)

        monkeypatch.setattr(policy, "file_digest", _flaky_once)

        # When: choice_inventory hashes the concurrently replaced entry
        observed = policy.choice_inventory(namespace)

        # Then: the retry succeeds and returns the exact post-replacement digest
        assert calls == 2
        assert observed == {
            f"{policy.CHOICE_CACHE}/fusion.textproto": hashlib.sha256(
                b"replaced-choice-bytes"
            ).hexdigest()
        }

    @pytest.mark.parametrize(
        ("relative_path", "target_exists", "target_is_directory"),
        (
            pytest.param(".tmp_live_file", True, False, id="namespace-live-tmp-file-symlink"),
            pytest.param(
                ".tmp_dangling_file", False, False, id="namespace-dangling-tmp-file-symlink"
            ),
            pytest.param(".tmp_live_dir", True, True, id="namespace-live-tmp-dir-symlink"),
            pytest.param(".tmp_dangling_dir", False, True, id="namespace-dangling-tmp-dir-symlink"),
            pytest.param("tmp", True, True, id="namespace-live-tmp-named-dir-symlink"),
            pytest.param("tmp", False, True, id="namespace-dangling-tmp-named-dir-symlink"),
            pytest.param(
                "tmp/hidden_link", True, False, id="namespace-symlink-inside-real-tmp-dir"
            ),
            pytest.param(
                f"{policy.CHOICE_CACHE}/.tmp_live_choice",
                True,
                False,
                id="choice-live-tmp-file-symlink",
            ),
            pytest.param(
                f"{policy.CHOICE_CACHE}/.tmp_dangling_choice",
                False,
                False,
                id="choice-dangling-tmp-file-symlink",
            ),
            pytest.param(
                f"{policy.CHOICE_CACHE}/tmp",
                True,
                True,
                id="choice-live-tmp-dir-symlink",
            ),
            pytest.param(
                f"{policy.CHOICE_CACHE}/tmp/hidden_link",
                False,
                False,
                id="choice-dangling-symlink-inside-real-tmp-dir",
            ),
        ),
    )
    def should_refuse_transient_and_nested_tmp_symlinks_when_admitting_or_inventorying(
        self,
        tmp_path: Path,
        relative_path: str,
        target_exists: bool,
        target_is_directory: bool,
    ) -> None:
        # Given: a trusted namespace containing a live or dangling transient symlink
        root, context = tmp_path / "cache", {"device": "uuid-tmp-symlink"}
        namespace = policy.select_namespace(root, context)
        external_target = tmp_path / "external_target"
        if target_exists:
            if target_is_directory:
                external_target.mkdir()
            else:
                external_target.write_bytes(b"external")
        link = namespace / relative_path
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(external_target, target_is_directory=target_is_directory)

        # When: select_namespace and (for choice entries) choice_inventory inspect the cache
        # Then: transient names never exempt symlink inodes or tmp subdirectories from refusal
        with pytest.raises(
            OSError, match="JAX tuning cache is not trusted owner-only writable storage"
        ):
            policy.select_namespace(root, context)
        if relative_path.startswith(f"{policy.CHOICE_CACHE}/"):
            with pytest.raises(
                OSError, match="JAX tuning cache is not trusted owner-only writable storage"
            ):
                policy.choice_inventory(namespace)
