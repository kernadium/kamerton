"""Executable-cache churn is not a change of selected numerical tuning choices."""

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.publication.same_computation import STORE_VARIABLE, tuning_choices


@pytest.mark.parametrize(
    "root",
    (
        pytest.param("jax-autotune", id="jax"),
        pytest.param("reactant-autotune", id="reactant"),
    ),
)
def test_should_bind_only_choices_when_compiler_observation_files_change(
    root: str,
    tmp_path: Path,
) -> None:
    # Given: a context, one saved choice, and separate compiler/observation caches.
    context = tmp_path / root / "device-context"
    choices = context / "xla_gpu_per_fusion_autotune_cache_dir"
    choices.mkdir(parents=True)
    (context / "context.json").write_bytes(b"context")
    selected = choices / "choice.pb"
    selected.write_bytes(b"choice")
    environment = {STORE_VARIABLE: str(tmp_path)}
    before = tuning_choices([root], environment)
    # When: a process records observations and populates its executable cache.
    (context / "observation.json").write_bytes(b"new observation")
    (context / "executable-cache").write_bytes(b"compiled program")
    # Then: these are not choices, but an actual choice mutation changes the identity.
    assert tuning_choices([root], environment) == before
    selected.write_bytes(b"changed choice")
    assert tuning_choices([root], environment) != before


def test_should_refuse_store_when_an_ancestor_redirects_to_another_directory(
    tmp_path: Path,
) -> None:
    # Given: a symlink redirecting the root, not merely one leaf file.
    target = tmp_path / "target"
    target.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)
    # When: the store is authenticated.
    # Then: the harness refuses to authenticate through that alias.
    with pytest.raises(BenchmarkError, match="symlink component"):
        tuning_choices(["jax-autotune"], {STORE_VARIABLE: str(alias)})


def test_should_bind_every_file_when_root_is_not_xla(tmp_path: Path) -> None:
    # Given: a Triton root holding saved choice files, including one sharing a .db-tshm suffix.
    directory = tmp_path / "triton-tile-choices"
    directory.mkdir()
    named = directory / "machine.db-tshm"
    named.write_bytes(b"tile 64")
    environment = {STORE_VARIABLE: str(tmp_path)}
    before = tuning_choices(["triton-tile-choices"], environment)
    # When: that file changes.
    named.write_bytes(b"tile 128")
    # Then: every file under a non-XLA root stays bound in the saved-choice manifest.
    assert tuning_choices(["triton-tile-choices"], environment) != before
