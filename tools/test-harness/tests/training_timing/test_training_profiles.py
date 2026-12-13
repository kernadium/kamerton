"""The release training grid: network profiles crossed with the two release optimizers."""

from __future__ import annotations

import json
import shutil
import struct
from contextlib import closing
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from kamerton_benchmark.forward_session.distinct_examples import (
    DISTINCT_EXAMPLE_COUNT,
)
from kamerton_benchmark.forward_session.workload_profile import (
    materialize_workload_profile,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.time_budget.training_cycle_inputs import TrainingInputLimits
from kamerton_benchmark.training_timing.training_profiles import (
    RECIPE_ID,
    load_training_profile,
    release_training_profiles,
    training_point_order,
)
from kamerton_canonical.runner.artifacts.fixture_artifacts import materialize_mode_fixture
from kamerton_canonical.runner.scenarios.scenario_generation import (
    generate_centered_unit_rows,
    materialize_fixture,
    scenario_definition,
)
from kamerton_canonical.tensorpack import TensorPackResourceBudget, decode_tensorpack

_ROOT = Path(__file__).resolve().parents[4]
_NETWORK_PROFILE = "benchmarks/profiles/network-1-batch1.json"
_PROFILE = "benchmarks/profiles/training-network-1-batch1-adamw32.json"
_STEPS = 4
_RECIPE_VALUES = ("learning_rate", "beta_one", "beta_two", "optimizer_epsilon", "weight_decay")
_TRAIN_INPUT_LIMITS = TrainingInputLimits(byte_limit=33_554_432, file_limit=3072)


def _scenario_recipe() -> dict[str, Decimal]:
    """SCEN-001's recipe values; each reads '<decimal> materialized once as binary32'."""
    decision = json.loads((_ROOT / "spec/decisions/SCEN-001.json").read_bytes())
    recipe = decision["normative_value"]["optimizer_recipe"]
    assert recipe["id"] == RECIPE_ID
    return {name: Decimal(text.split()[0]) for name, text in recipe["values"].items()}


def _binary32(value: Decimal) -> float:
    """Round once to IEEE-754 binary32, nearest with ties to even, as OPT-STATE-001 requires."""
    rounded: float = struct.unpack("<f", struct.pack("<f", float(value)))[0]
    return rounded


def _small_tree(root: Path, optimizer_changes: JsonObject) -> Path:
    """One network profile and one training profile whose fields are changed as given."""
    (root / "benchmarks/profiles").mkdir(parents=True)
    shutil.copy2(_ROOT / _NETWORK_PROFILE, root / _NETWORK_PROFILE)
    document = json.loads((_ROOT / _PROFILE).read_bytes())
    document.update(optimizer_changes)
    (root / _PROFILE).write_text(json.dumps(document), encoding="utf-8")
    return root


def test_should_cross_both_networks_and_batches_with_both_optimizers_when_reading_the_grid() -> (
    None
):
    # Given: the committed training profiles
    # When: the release grid is read
    profiles = release_training_profiles(_ROOT)
    # Then: networks 1 and 2 at batches 1 and 16,384 in smallest-to-largest numeric order
    assert [profile.point_id for profile in profiles] == [
        f"network_{network}_batch{batch}_{optimizer}"
        for network in (1, 2)
        for batch in (1, 16384)
        for optimizer in ("adamw32", "hybrid_blockwise_adamw8bit")
    ]


def test_should_order_training_profiles_numerically_when_batches_and_networks_vary_in_width(
    tmp_path: Path,
) -> None:
    # Given: training profiles whose ASCII filenames disagree with numeric batch order
    (tmp_path / "benchmarks/profiles").mkdir(parents=True)
    net_by_id = {
        "network_1": "benchmarks/profiles/network-1-batch1.json",
        "network_2": "benchmarks/profiles/network-2-batch1.json",
    }
    base_train = json.loads((_ROOT / _PROFILE).read_bytes())
    specs = (
        ("network_2", 16384, "adamw32"),
        ("network_2", 64, "adamw32"),
        ("network_1", 16384, "adamw32"),
        ("network_1", 64, "hybrid_blockwise_adamw8bit"),
        ("network_1", 1024, "adamw32"),
        ("network_1", 256, "adamw32"),
        ("network_1", 64, "adamw32"),
        ("network_1", 16, "adamw32"),
        ("network_1", 1, "adamw32"),
        ("network_2", 1, "adamw32"),
    )
    for network_id, batch_size, optimizer in specs:
        base_net = json.loads((_ROOT / net_by_id[network_id]).read_bytes())
        net_slug = network_id.replace("_", "-")
        net_rel = f"benchmarks/profiles/{net_slug}-batch{batch_size}.json"
        net_doc = {
            **base_net,
            "workload_configuration": {
                **base_net["workload_configuration"],
                "batch_size": batch_size,
            },
        }
        (tmp_path / net_rel).write_text(json.dumps(net_doc), encoding="utf-8")
        opt_slug = optimizer.replace("_", "-")
        train_rel = f"benchmarks/profiles/training-{net_slug}-batch{batch_size}-{opt_slug}.json"
        train_doc = {
            **base_train,
            "network_profile": net_rel,
            "optimizer_configuration": {
                **base_train["optimizer_configuration"],
                "optimizer_variant": optimizer,
            },
        }
        (tmp_path / train_rel).write_text(json.dumps(train_doc), encoding="utf-8")

    # When: loading the training profiles through release_training_profiles
    ordered = [profile.point_id for profile in release_training_profiles(tmp_path)]

    # Then: points sort smallest-to-largest by (network number, batch size, release optimizer)
    assert ordered == [
        "network_1_batch1_adamw32",
        "network_1_batch16_adamw32",
        "network_1_batch64_adamw32",
        "network_1_batch64_hybrid_blockwise_adamw8bit",
        "network_1_batch256_adamw32",
        "network_1_batch1024_adamw32",
        "network_1_batch16384_adamw32",
        "network_2_batch1_adamw32",
        "network_2_batch64_adamw32",
        "network_2_batch16384_adamw32",
    ]
    assert (
        training_point_order("network_1", 16384, "adamw32", "network_1_batch16384_adamw32")
        < training_point_order("network_2", 1, "adamw32", "network_2_batch1_adamw32")
        < training_point_order("network_10", 1, "adamw32", "network_10_batch1_adamw32")
    )
    for bad_network in ("custom_net", "network_0", "network_-1"):
        with pytest.raises(BenchmarkError, match="unknown training network id") as err_net:
            training_point_order(bad_network, 1, "adamw32", "bad_point")
        assert err_net.value.code == "BENCH_TRAINING_PROFILE"
    with pytest.raises(BenchmarkError, match="the optimizer must be one of") as err_opt:
        training_point_order("network_1", 1, "sgd", "network_1_batch1_sgd")
    assert err_opt.value.code == "BENCH_TRAINING_PROFILE"


def test_should_carry_the_scenario_recipe_rounded_once_when_a_profile_is_loaded() -> None:
    # Given: the optimizer recipe SCEN-001 states, rounded once to binary32
    expected = {name: _binary32(value) for name, value in _scenario_recipe().items()}
    # When: every committed training profile is loaded
    profiles = release_training_profiles(_ROOT)
    # Then: each states the recipe's own decimals and carries the same rounded values
    for profile in profiles:
        stated = json.loads((_ROOT / str(profile.reference["path"])).read_bytes())
        assert {
            name: Decimal(str(stated["optimizer_configuration"][name])) for name in _RECIPE_VALUES
        } == _scenario_recipe()
        assert {name: profile.optimizer_configuration[name] for name in _RECIPE_VALUES} == expected
        assert profile.optimizer_configuration["variant_payload"] == {}


def test_should_train_every_step_with_the_profile_optimizer_when_its_workload_is_written(
    tmp_path: Path,
) -> None:
    # Given: one training profile on the network-1, batch-1 forward operands
    root = _small_tree(tmp_path, {})
    profile = load_training_profile(root, Path(_PROFILE))
    # When: omitting authenticated training limits fails closed; passing them writes the workload
    with (
        closing(FileStore(root / "build/missing-limits")) as missing_store,
        pytest.raises(BenchmarkError, match="train_input_byte_limit") as err_missing,
    ):
        materialize_workload_profile(
            root, missing_store, Path("build/missing-limits"), profile.workload, step_count=1
        )
    assert err_missing.value.code == "BENCH_WORKLOAD_PROFILE"
    with closing(FileStore(root / "build/training")) as store:
        reference = materialize_workload_profile(
            root,
            store,
            Path("build/training"),
            replace(profile.workload, training_limits=_TRAIN_INPUT_LIMITS),
            step_count=_STEPS,
        )
    workload = load_json(root / str(reference["path"]), "training workload")
    descriptor = load_json(root / "build/training/descriptor.json", "workload descriptor")
    # Then: every step trains with the profile's optimizer on the forward point's batch
    assert workload["optimizer_configuration"] == profile.optimizer_configuration
    assert workload["workload_configuration"] == {
        "batch_size": 1,
        "loss_identity": "mean_squared_error",
    }
    steps = require_array(workload["steps"], "steps")
    assert len(steps) == _STEPS
    assert (
        len(
            {
                (
                    require_object(require_object(step, "step")["input"], "input")["sha256"],
                    require_object(require_object(step, "step")["target"], "target")["sha256"],
                )
                for step in steps
            }
        )
        == _STEPS
    )
    assert (
        descriptor["input_policy"]
        == f"cyclic {_STEPS} distinct-example deterministic logical input/target batches "
        "drawn sequentially from the registered 2a streams (no example tiling) "
        "at every training step"
    )
    assert descriptor["training_inputs"] == {
        "distinct_example_count": _STEPS,
        "batch_count": _STEPS,
        "input_byte_count": sum(
            int(str(require_object(require_object(step, "step")["input"], "input")["byte_count"]))
            + int(
                str(require_object(require_object(step, "step")["target"], "target")["byte_count"])
            )
            for step in steps
        ),
    }
    assert not (root / "build/training/examples.tpk").exists()
    assert "every step trains them" in str(descriptor["trajectory"])
    assert descriptor["diagnostic_id"] == profile.workload.diagnostic_id


def test_should_stream_strictly_distinct_training_examples_when_materializing_batches(
    tmp_path: Path,
) -> None:
    # Given: registered 2a stream parameters matching network-1 shapes
    base = scenario_definition("2a")
    ref_def = replace(
        base,
        graph_configuration=replace(base.graph_configuration, input_width=32, output_width=1),
        workload_configuration=replace(
            base.workload_configuration, batch_size=DISTINCT_EXAMPLE_COUNT
        ),
    )
    assert ref_def.input_stream_id is not None and ref_def.target_stream_id is not None

    # When: generating 251 rows via canonical bulk generate_centered_unit_rows vs fixture helper
    ref_fixture = materialize_fixture(ref_def)
    ref_operands = materialize_mode_fixture(
        ref_def.graph_configuration,
        ref_def.workload_configuration,
        ref_fixture.input_data,
        ref_fixture.target,
        "fp32",
    )
    vec_inputs = generate_centered_unit_rows(
        stream_id=ref_def.input_stream_id,
        seed=ref_def.initialization_input.parameter_seed,
        row_count=DISTINCT_EXAMPLE_COUNT,
        width=32,
    )
    vec_targets = generate_centered_unit_rows(
        stream_id=ref_def.target_stream_id,
        seed=ref_def.initialization_input.parameter_seed,
        row_count=DISTINCT_EXAMPLE_COUNT,
        width=1,
    )

    # Then: canonical bulk PRNG-001 matches canonical fixture operands bit-for-bit
    assert vec_inputs.tobytes(order="C") == ref_operands.input_record.payload
    assert vec_targets.tobytes(order="C") == ref_operands.target_record.payload

    # And: a large-batch (512 > 251) training workload streams strictly distinct rows (zero tiling)
    large_batch = 512
    batch_count = 4
    root = _small_tree(tmp_path, {})
    net_doc = json.loads((root / _NETWORK_PROFILE).read_bytes())
    net_doc["workload_configuration"]["batch_size"] = large_batch
    (root / _NETWORK_PROFILE).write_text(json.dumps(net_doc), encoding="utf-8")
    profile = load_training_profile(root, Path(_PROFILE))
    with closing(FileStore(root / "build/large-train")) as store:
        ref = materialize_workload_profile(
            root,
            store,
            Path("build/large-train"),
            replace(profile.workload, training_limits=_TRAIN_INPUT_LIMITS),
            step_count=batch_count,
        )
    workload = load_json(root / str(ref["path"]), "large training workload")
    descriptor = load_json(root / "build/large-train/descriptor.json", "descriptor")
    assert not (root / "build/large-train/examples.tpk").exists()
    assert "distinct_examples" not in descriptor
    t_inputs = require_object(descriptor["training_inputs"], "training_inputs")
    assert t_inputs["batch_count"] == batch_count
    assert t_inputs["distinct_example_count"] == batch_count * large_batch
    all_rows: list[bytes] = []
    for step in require_array(workload["steps"], "steps"):
        inp_ref = require_object(require_object(step, "step")["input"], "input")
        payload = (root / str(inp_ref["path"])).read_bytes()
        rec = decode_tensorpack(
            payload,
            expected_sha256=str(inp_ref["sha256"]),
            resource_budget=TensorPackResourceBudget(
                maximum_file_byte_count=len(payload),
                maximum_tensor_count=1,
                maximum_total_payload_byte_count=len(payload),
            ),
        )[0]
        arr = np.frombuffer(rec.payload, dtype=np.float32).reshape(large_batch, 32)
        all_rows.extend(arr[idx].tobytes() for idx in range(large_batch))
    assert len(set(all_rows)) == batch_count * large_batch


def test_should_cap_large_batch_training_stream_at_byte_limit_when_materializing_16384(
    tmp_path: Path,
) -> None:
    # Given: a network-1 training profile at batch size 16384 under default 32 MiB / 3072 limits
    big_root = _small_tree(tmp_path / "big", {})
    big_net = json.loads((big_root / _NETWORK_PROFILE).read_bytes())
    big_net["workload_configuration"]["batch_size"] = 16384
    (big_root / _NETWORK_PROFILE).write_text(json.dumps(big_net), encoding="utf-8")
    big_profile = load_training_profile(big_root, Path(_PROFILE))

    # When: materializing the 2,045-step cyclic training workload with plan-configured limits
    with closing(FileStore(big_root / "build/big-train")) as store:
        materialize_workload_profile(
            big_root,
            store,
            Path("build/big-train"),
            replace(big_profile.workload, training_limits=_TRAIN_INPUT_LIMITS),
            step_count=2045,
        )

    # Then: K is capped by train_input_byte_limit at 15 batches (245,760 distinct examples)
    big_desc = load_json(big_root / "build/big-train/descriptor.json", "big descriptor")
    big_ti = require_object(big_desc["training_inputs"], "big training_inputs")
    expected_big_batches = 15
    expected_big_examples = 245_760
    expected_input_byte_limit = 33_554_432
    assert big_ti["batch_count"] == expected_big_batches
    assert big_ti["distinct_example_count"] == expected_big_examples
    assert int(str(big_ti["input_byte_count"])) <= expected_input_byte_limit


def test_should_keep_single_batch_when_one_pair_exceeds_train_input_byte_limit(
    tmp_path: Path,
) -> None:
    # Given: a training workload whose single (input, target) pair exceeds train_input_byte_limit
    tiny_byte_limit = 100
    batch_size = 512
    root = _small_tree(tmp_path, {})
    net_doc = json.loads((root / _NETWORK_PROFILE).read_bytes())
    net_doc["workload_configuration"]["batch_size"] = batch_size
    (root / _NETWORK_PROFILE).write_text(json.dumps(net_doc), encoding="utf-8")
    profile = load_training_profile(root, Path(_PROFILE))

    # When: materializing the cyclic training workload under that tight byte budget
    with closing(FileStore(root / "build/single-over-limit")) as store:
        materialize_workload_profile(
            root,
            store,
            Path("build/single-over-limit"),
            replace(
                profile.workload,
                training_limits=TrainingInputLimits(byte_limit=tiny_byte_limit, file_limit=3072),
            ),
            step_count=_STEPS,
        )

    # Then: K falls back to 1 batch (batch_size distinct examples) rather than failing
    over_desc = load_json(root / "build/single-over-limit/descriptor.json", "over descriptor")
    over_ti = require_object(over_desc["training_inputs"], "over training_inputs")
    assert over_ti["batch_count"] == 1
    assert over_ti["distinct_example_count"] == batch_size
    assert int(str(over_ti["input_byte_count"])) > tiny_byte_limit


@pytest.mark.parametrize(
    ("changes", "message"),
    (
        pytest.param(
            {"optimizer_recipe_id": "another_recipe"}, "optimizer recipe must be", id="recipe"
        ),
        pytest.param(
            {"optimizer_configuration": {"optimizer_variant": "muon_hybrid32"}},
            "must be one of adamw32, hybrid_blockwise_adamw8bit",
            id="variant",
        ),
        pytest.param({"schema": "kamerton.other/v1"}, "version differs", id="schema"),
        pytest.param({"batch_size": 4}, "batch_size", id="extra-field"),
    ),
)
def test_should_refuse_the_profile_when_it_leaves_the_release_recipe_or_optimizers(
    tmp_path: Path, changes: JsonObject, message: str
) -> None:
    # Given: a training profile changed away from the release recipe, optimizers or format
    root = _small_tree(tmp_path, changes)
    # When: it is loaded
    with pytest.raises(BenchmarkError, match=message) as refusal:
        load_training_profile(root, Path(_PROFILE))
    # Then: the refusal names the profile rule, before any plan is written
    assert refusal.value.code in {"BENCH_TRAINING_PROFILE", "BENCH_SCHEMA_FIELDS"}


@pytest.mark.parametrize(
    ("value_changes", "message"),
    (
        pytest.param({"learning_rate": "0.01"}, "must be numbers", id="text-value"),
        pytest.param({"beta_one": 1.5}, "invalid optimizer configuration", id="out-of-domain"),
        pytest.param({"variant_payload": {"rank": 1}}, "take no payload", id="payload"),
    ),
)
def test_should_refuse_the_optimizer_when_a_value_is_not_a_valid_number(
    tmp_path: Path, value_changes: JsonObject, message: str
) -> None:
    # Given: a training profile whose optimizer has an invalid value or payload
    optimizer = json.loads((_ROOT / _PROFILE).read_bytes())["optimizer_configuration"]
    root = _small_tree(tmp_path, {"optimizer_configuration": {**optimizer, **value_changes}})
    # When: it is loaded
    with pytest.raises(BenchmarkError, match=message) as refusal:
        load_training_profile(root, Path(_PROFILE))
    # Then: the canonical configuration rules refuse it
    assert refusal.value.code == "BENCH_TRAINING_PROFILE"
