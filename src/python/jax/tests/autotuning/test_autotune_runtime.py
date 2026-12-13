"""Given/When/Then HOST controls using fakes, never a JAX or HIP device import."""

import atexit
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from kamerton_jax._internal import autotune_policy as policy
from kamerton_jax._internal import autotune_runtime as runtime


class _Device:
    device_kind = "fake GPU"
    compute_capability = "gfx1151"


class _DeviceType:
    name = "kDLROCM"


class _Array:
    def __init__(self, device: _Device | None = None) -> None:
        self.device = device or _Device()

    def devices(self) -> set[_Device]:
        return {self.device}

    def unsafe_buffer_pointer(self) -> int:
        return 1234

    def __dlpack_device__(self) -> tuple[_DeviceType, int]:
        return _DeviceType(), 0


class _Configuration:
    def __init__(self) -> None:
        self.options: dict[str, object] = {}

    def update(self, name: str, value: object) -> None:
        self.options[name] = value


@pytest.fixture(autouse=True)
def _isolated_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(runtime, "_STATE", runtime._State())
    monkeypatch.setattr(atexit, "register", lambda _callback: None)
    monkeypatch.setenv(runtime.TUNING_STORE_SETTING, str(tmp_path))
    monkeypatch.delenv("XLA_FLAGS", raising=False)


class WhenNativeCachingIsPrepared:
    def should_import_the_helpers_without_importing_jax(self) -> None:
        # Given: a fresh interpreter, independent of JAX imports in other test modules
        root = Path(__file__).resolve().parents[5]
        environment = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                str(root / path)
                for path in (
                    "src/python/jax/src",
                    "src/python/shared/src",
                    "canonical-reference/src",
                )
            ),
        }
        # When: it imports the real helpers with the ordinary project dependencies
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from kamerton_jax._internal import "
                "autotune_policy, autotune_runtime; assert 'jax' not in sys.modules; "
                "assert 'jax_plugins.xla_rocm10' not in sys.modules",
            ],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        # Then: no JAX plugin or device runtime was imported or initialized
        assert completed.returncode == 0, completed.stderr

    def should_use_the_existing_jax_configuration_doorway_without_tuning_options(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a trustworthy selected-device context, with no physical observation claimed
        monkeypatch.setattr(runtime, "_context", lambda _array, _device: {"uuid": "a"})
        array, configuration = _Array(), _Configuration()
        # When: the same ordinary route admits its native allocation twice
        runtime.prepare_gpu_array(array, configuration)
        runtime.prepare_gpu_array(array, configuration)
        # Then: only existing cache configuration is selected; default tuning is untouched
        assert configuration.options == {
            "jax_enable_compilation_cache": True,
            "jax_compilation_cache_dir": str(runtime.observation().namespace),
            "jax_persistent_cache_enable_xla_caches": policy.CHOICE_CACHE,
        }
        assert runtime.observation().assessment == "not_assessed"
        assert runtime.observation().reason is None

    @pytest.mark.parametrize(
        "failure",
        (OSError("no build id"), AttributeError("no cache API")),
        ids=("missing-driver-identity", "missing-api"),
    )
    def should_keep_tuning_on_and_explain_unavailable_identity_or_api(
        self,
        monkeypatch: pytest.MonkeyPatch,
        failure: Exception,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # Given: actual required identity or cache support cannot be obtained
        def missing(_array: object, _device: object) -> dict[str, object]:
            raise failure

        monkeypatch.setattr(runtime, "_context", missing)
        configuration = _Configuration()
        # When: native admission attempts identity-scoped caching
        runtime.prepare_gpu_array(_Array(), configuration)
        # Then: no guessed/unpartitioned cache is used or not_repeatable verdict fabricated
        assert configuration.options == {
            "jax_enable_compilation_cache": False,
            "jax_persistent_cache_enable_xla_caches": None,
        }
        assert runtime.observation() == runtime.CacheObservation("not_assessed", None, str(failure))
        assert "autotuning stays ON" in capsys.readouterr().err

    def should_recheck_disabling_overrides_and_refuse_switching_selected_gpu(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one already-configured selected GPU context
        monkeypatch.setattr(runtime, "_context", lambda _array, _device: {"uuid": "a"})
        array, configuration = _Array(), _Configuration()
        runtime.prepare_gpu_array(array, configuration)
        # When: another device or tuning-off override is admitted
        # Then: neither can silently change the configured ordinary context
        with pytest.raises(ValueError, match="one selected GPU"):
            runtime.prepare_gpu_array(_Array(), configuration)
        monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_autotune_level=0")
        with pytest.raises(ValueError, match="cannot be disabled"):
            runtime.prepare_gpu_array(array, configuration)

    def should_record_actual_choice_entries_without_claiming_reload(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a native cache namespace containing one choice and one executable
        monkeypatch.setattr(runtime, "_context", lambda _array, _device: {"uuid": "a"})
        runtime.prepare_gpu_array(_Array(), _Configuration())
        namespace = runtime.observation().namespace
        assert namespace is not None
        (namespace / policy.CHOICE_CACHE / "choice.textproto").write_bytes(b"choice")
        (namespace / "executable-cache").write_bytes(b"program")
        # When: process-local cache observations are retained
        runtime.retain_observation()
        # Then: actual choice identity is separate from executable hits and repeatability
        records = list((namespace / "observations").glob("*.json"))
        record = json.loads(records[0].read_bytes())
        assert list(record["choice_entries"]) == [f"{policy.CHOICE_CACHE}/choice.textproto"]
        assert record["assessment"] == "not_assessed"
        assert "not observed" in record["reason"]

    def should_disable_only_persistence_if_the_existing_cache_api_is_unsupported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: actual cache configuration fails after a valid selected-device join
        monkeypatch.setattr(runtime, "_context", lambda _array, _device: {"uuid": "a"})
        configuration = _Configuration()

        def unsupported(name: str, value: object) -> None:
            if name == "jax_persistent_cache_enable_xla_caches":
                raise AttributeError("pinned cache API unavailable")
            configuration.options[name] = value

        monkeypatch.setattr(configuration, "update", unsupported)
        # When: the supported configuration doorway is attempted
        runtime.prepare_gpu_array(_Array(), configuration)
        # Then: persistence is off with a concrete reason; tuning was never configured off
        assert configuration.options["jax_enable_compilation_cache"] is False
        assert runtime.observation().namespace is None
        assert runtime.observation().reason == "pinned cache API unavailable"
        assert runtime.observation().assessment == "not_assessed"


class _Function:
    def __init__(
        self, name: str, calls: list[tuple[str, tuple[object, ...]]], failure: str | None
    ) -> None:
        self.name, self.calls = name, calls
        self.failure = failure

    def __call__(self, *arguments: object) -> int:
        self.calls.append((self.name, arguments))
        if self.name == self.failure:
            return 1
        target = cast(ctypes.c_void_p, arguments[0])
        if self.name == "hipDeviceGetUuid":
            ctypes.memmove(target, b"u" * 16, 16)
        elif self.name == "hipDeviceGetPCIBusId":
            ctypes.memmove(target, b"0000:63:00.0\0", 13)
        else:
            ctypes.cast(target, ctypes.POINTER(ctypes.c_int)).contents.value = (
                7 if self.name == "hipPointerGetAttribute" else 100000
            )
        return 0


class _Library:
    def __init__(
        self, calls: list[tuple[str, tuple[object, ...]]], failure: str | None = None
    ) -> None:
        self.calls = calls
        self.failure = failure

    def __getattr__(self, name: str) -> _Function:
        return _Function(name, self.calls, self.failure)


class WhenRuntimeIdentitiesAreObserved:
    @pytest.mark.parametrize(
        ("failure", "expected_message"),
        (
            (
                "hipPointerGetAttribute",
                "selected JAX allocation did not expose its HIP device ordinal",
            ),
            ("hipDeviceGetUuid", "selected HIP device identity query failed: hipDeviceGetUuid"),
            (
                "hipDeviceGetPCIBusId",
                "selected HIP device identity query failed: hipDeviceGetPCIBusId",
            ),
            ("hipDriverGetVersion", "loaded HIP version query failed: hipDriverGetVersion"),
            ("hipRuntimeGetVersion", "loaded HIP version query failed: hipRuntimeGetVersion"),
        ),
        ids=("allocation-device", "uuid", "pci", "driver-api", "runtime-api"),
    )
    def should_refuse_each_unavailable_selected_runtime_identity(
        self, monkeypatch: pytest.MonkeyPatch, failure: str, expected_message: str
    ) -> None:
        # Given: one required actual selected-provider identity query fails
        monkeypatch.setattr(ctypes, "CDLL", lambda _path, **_kwargs: _Library([], failure))
        # When: the allocation-bound identity is observed
        # Then: no ordinal, UUID, PCI identity or version is guessed as a substitute
        with pytest.raises(OSError, match=expected_message):
            runtime._hip_identity(Path("/loaded/libamdhip64.so"), 1234)

    @pytest.mark.parametrize(
        "condition",
        ("valid", "wrong-driver", "empty-note"),
        ids=("actual-note", "wrong-driver", "missing-build-identity"),
    )
    def should_require_selected_pci_driver_and_real_build_note_bytes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, condition: str
    ) -> None:
        # Given: a selected PCI device and a kernel module note, represented by HOST fixtures
        bus, pci = "0000:63:00.0", tmp_path / "pci"
        (pci / bus).mkdir(parents=True)
        driver = tmp_path / ("other" if condition == "wrong-driver" else "amdgpu")
        driver.mkdir()
        (pci / bus / "driver").symlink_to(driver, target_is_directory=True)
        note = tmp_path / "build-note"
        note.write_bytes(b"" if condition == "empty-note" else b"native-build-note")

        def host_path(name: str) -> Path:
            return pci if name == "/sys/bus/pci/devices" else note

        monkeypatch.setattr(runtime, "Path", host_path)
        # When: the selected device is joined to its actual kernel-driver build identity
        # Then: wrong/missing native identities are refused, never replaced with srcversion
        if condition != "valid":
            expected_message = (
                "selected HIP PCI device is not bound to the loaded amdgpu driver"
                if condition == "wrong-driver"
                else "loaded amdgpu driver build identity is unavailable"
            )
            with pytest.raises(OSError, match=expected_message):
                runtime._driver_identity(bus)
        else:
            assert runtime._driver_identity(bus)["amdgpu_build_note_sha256"] == policy.file_digest(
                note
            )

    def should_join_actual_loaded_library_lock_target_and_driver_identities(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: selected allocation and already-loaded provider identities, never device ID guesses
        paths = tuple(
            tmp_path / name
            for name in ("libamdhip64.so", "xla_rocm_plugin.so", "libhipblaslt.so", "libMIOpen.so")
        )
        for path in paths:
            path.write_bytes(b"fake SDK bytes")
        monkeypatch.setattr(runtime, "_loaded_libraries", lambda: paths)

        def allocation_identity(_library: Path, pointer: int) -> dict[str, object]:
            assert pointer == 1234
            return {"uuid": "selected-uuid", "pci": "0000:63:00.0"}

        monkeypatch.setattr(runtime, "_hip_identity", allocation_identity)
        monkeypatch.setattr(runtime, "_driver_identity", lambda _bus: {"build_id": "native-note"})
        monkeypatch.setattr("importlib.metadata.version", lambda _name: "a")
        monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_autotune_level=4")
        # When: the cache context is computed without any device or SDK calls
        context = runtime._context(_Array(), _Device())
        # Then: all concrete identities and compiler options contribute to namespace selection
        assert context["device"] == {"uuid": "selected-uuid", "pci": "0000:63:00.0"}
        assert context["driver"] == {"build_id": "native-note"}
        assert context["loaded_gpu_libraries"] == {
            str(path): policy.file_digest(path) for path in paths
        }
        assert context["xla_flags"] == "--xla_gpu_autotune_level=4"
        assert set(cast(dict[str, str], context["locks"])) == {
            "python_jax-rocm-runtime.lock.txt",
            "quality.lock.txt",
        }

    @pytest.mark.parametrize("bad_inode", (False, True), ids=("original", "replaced"))
    def should_authenticate_mapped_library_inodes_and_deduplicate_segments(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_inode: bool
    ) -> None:
        # Given: two mappings of one provider, or a replaced provider pathname
        library = tmp_path / "libamdhip64.so"
        library.write_bytes(b"fake SDK bytes")
        inode = library.stat().st_ino + int(bad_inode)
        line = f"1000-2000 r--p 0000 00:00 {inode} {library}\n"
        monkeypatch.setattr(Path, "read_text", lambda _path: line * 2)
        # When: actual mapped providers are collected
        # Then: exact bytes are selected once; replacement is not trusted
        if bad_inode:
            with pytest.raises(OSError, match="inode differs"):
                runtime._loaded_libraries()
        else:
            assert runtime._loaded_libraries() == (library,)

    def should_bind_uuid_to_the_allocation_device_not_a_global_jax_id(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the actual allocation belongs to HIP device7, not JAX/global ID0
        calls: list[tuple[str, tuple[object, ...]]] = []
        modes: list[int] = []

        def already_loaded(_path: str, *, mode: int) -> ctypes.CDLL:
            modes.append(mode)
            return cast(ctypes.CDLL, _Library(calls))

        monkeypatch.setattr(ctypes, "CDLL", already_loaded)
        # When: only the already-loaded provider's identity functions are used
        identity = runtime._hip_identity(Path("/loaded/libamdhip64.so"), 1234)
        # Then: UUID/PCI queries use the pointer-derived ordinal and no provider is loaded
        assert identity["pci"] == "0000:63:00.0"
        assert identity["uuid"] == (b"u" * 16).hex()
        assert modes == [os.RTLD_NOLOAD | os.RTLD_LOCAL]
        assert calls[1][1][-1] == calls[2][1][-1] == 7
        assert calls[0][1][1] == 9

    def should_refuse_missing_or_ambiguous_loaded_provider(self, tmp_path: Path) -> None:
        # Given: no provider or two possible loaded providers
        paths = tuple(tmp_path / f"libamdhip64.so.{version}" for version in (1, 2))
        for path in paths:
            path.write_bytes(b"fake-library")
        # When: native context requests one actually loaded HIP provider
        # Then: neither case substitutes a guessed installation path
        for candidates in ((), paths):
            with pytest.raises(OSError, match="one actually loaded"):
                runtime._one_library(candidates, "libamdhip64.so")
