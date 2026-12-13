"""The release training grid: one network profile and one release optimizer per training profile.

Each benchmarks/profiles/training-*.json names a committed network profile, which fixes the network,
its batch size, the loss and the operands, and one of the two mandatory optimizer variants of
OPT-STATE-001 with the optimizer recipe of SCEN-001 (scen001_optimizer_recipe_v1). The forward
point and the training point of one network and batch size therefore time the same network on the
same examples. The canonical configuration materializes and validates the optimizer values.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    parse_json_bytes,
    require_exact_fields,
    require_object,
    require_string,
)
from ..runtime.route_inputs import authenticated_reference
from ..storage.artifacts import file_record

if TYPE_CHECKING:
    from ..forward_session.workload_profile import WorkloadProfile

PROFILE_DIRECTORY = Path("benchmarks/profiles")
PROFILE_PATTERN = "training-*.json"
PROFILE_SCHEMA = "kamerton.benchmark-training-profile/v1"
# contract: SCEN-001 normative_value.optimizer_recipe.id; the only optimizer recipe a decision
# states. OPT-STATE-001 selects no learning-rate, beta, epsilon or decay defaults of its own.
RECIPE_ID = "scen001_optimizer_recipe_v1"
# contract: OPT-STATE-001 invariants[0], the only mandatory optimizer variants.
RELEASE_OPTIMIZERS = ("adamw32", "hybrid_blockwise_adamw8bit")
_FIELDS = frozenset({"schema", "network_profile", "optimizer_recipe_id", "optimizer_configuration"})


@dataclass(frozen=True, slots=True)
class TrainingProfile:
    """One authenticated training point: a network at one batch size and one optimizer."""

    reference: JsonObject
    # The network profile's operands with this profile's canonical optimizer configuration.
    workload: WorkloadProfile

    @property
    def optimizer_configuration(self) -> JsonObject:
        return require_object(self.workload.optimizer_configuration, "optimizer configuration")

    @property
    def optimizer_variant(self) -> str:
        return require_string(self.optimizer_configuration["optimizer_variant"], "optimizer")

    @property
    def point_id(self) -> str:
        """Network, batch size and optimizer: 'network_1_batch1_adamw32'."""
        workload = self.workload
        return f"{workload.network_id}_batch{workload.batch_size}_{self.optimizer_variant}"


def load_training_profile(root: Path, path: Path) -> TrainingProfile:
    """Authenticate one training profile, its network profile and its optimizer values."""
    # Loaded on use, as plan preparation does, so the command line does not import the canonical
    # reference until a plan or report needs a profile.
    loader = importlib.import_module("..forward_session.workload_profile", __package__)
    reference = file_record(root, root / path)
    document = parse_json_bytes(authenticated_reference(root, reference), "training profile")
    require_exact_fields(document, _FIELDS, "training profile")
    if document["schema"] != PROFILE_SCHEMA:
        raise BenchmarkError("BENCH_TRAINING_PROFILE", "training profile version differs")
    if document["optimizer_recipe_id"] != RECIPE_ID:
        raise BenchmarkError("BENCH_TRAINING_PROFILE", f"the optimizer recipe must be {RECIPE_ID}")
    optimizer = require_object(document["optimizer_configuration"], "optimizer configuration")
    if optimizer.get("optimizer_variant") not in RELEASE_OPTIMIZERS:
        raise BenchmarkError(
            "BENCH_TRAINING_PROFILE",
            "the optimizer must be one of " + ", ".join(RELEASE_OPTIMIZERS),
        )
    network = cast(
        "WorkloadProfile",
        loader.load_workload_profile(
            root, Path(require_string(document["network_profile"], "network profile"))
        ),
    )
    selected = cast(JsonObject, loader.training_optimizer_configuration(root, network, optimizer))
    return TrainingProfile(reference, replace(network, optimizer_configuration=selected))


def _network_order(network_id: str) -> int:
    suffix = network_id.removeprefix("network_")
    if network_id.startswith("network_") and suffix.isascii() and suffix.isdigit():
        number = int(suffix)
        if number >= 1:
            return number
    raise BenchmarkError("BENCH_TRAINING_PROFILE", f"unknown training network id {network_id!r}")


def training_point_order(
    network_id: str, batch_size: int, optimizer_variant: str, point_id: str
) -> tuple[int, int, int, str]:
    """Smallest-to-largest numeric order: network number, batch size, then release optimizer."""
    network_rank = _network_order(network_id)
    if optimizer_variant not in RELEASE_OPTIMIZERS:
        raise BenchmarkError(
            "BENCH_TRAINING_PROFILE",
            "the optimizer must be one of " + ", ".join(RELEASE_OPTIMIZERS),
        )
    optimizer_rank = RELEASE_OPTIMIZERS.index(optimizer_variant)
    return (network_rank, batch_size, optimizer_rank, point_id)


def release_training_profiles(root: Path) -> tuple[TrainingProfile, ...]:
    """Every committed training profile, ordered numerically smallest-to-largest."""
    paths = sorted((root / PROFILE_DIRECTORY).glob(PROFILE_PATTERN))
    if not paths:
        raise BenchmarkError("BENCH_TRAINING_PROFILE", "no training profile is committed")
    loaded = [load_training_profile(root, path.relative_to(root)) for path in paths]
    loaded.sort(
        key=lambda profile: training_point_order(
            profile.workload.network_id,
            profile.workload.batch_size,
            profile.optimizer_variant,
            profile.point_id,
        )
    )
    return tuple(loaded)
