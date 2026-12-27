{"title":"Explicit learning checks","summary":"Fashion-MNIST task and route checks."}
---
# Explicit learning checks

Learning checks remain explicit commands and are never executed during ordinary builds, tests or
clean-checkout verification. They stay development-only, untimed and non-publishable
(`publication_eligible=false`, `training_qualification=false`).

## Task specification

Task parameters live in `benchmarks/learning-task-settings.json` (`{{fact:learning_block_count}}`-block network width `{{fact:learning_model_width}}`,
intermediate width `{{fact:learning_intermediate_width}}`, `{{fact:learning_loss}}`, batch size `{{fact:learning_batch_size}}`, `{{fact:learning_step_count}}` non-repeating Fashion-MNIST
training steps and `{{fact:learning_heldout_batches}}` held-out evaluation batches of `{{fact:learning_batch_size}}` examples). Dataset decoding remains
isolated in `fashion_mnist.py` with zero engine imports, materialized tasks stay plain JSON and
TensorPack data, and the harness draws non-repeating train ({{fact:learning_train_examples}} of 60,000) and held-out
({{fact:learning_heldout_examples}} of 10,000) rows deterministically using `PRNG-001` (`Philox4x32-10` with unbiased
32-bit rejection sampling on streams `0x5000000000000007` and `0x5000000000000008`, seed `{{fact:learning_seed}}`)
before executing engines through the protocol.

Pure guessing is defined as the constant empirical class-prior cross-entropy across those same
`{{fact:learning_heldout_batches}}` held-out batches (`N = {{fact:learning_heldout_examples}}`): `-sum_{c=0..9} p_c * ln(p_c)` where `p_c = n_c / N`.
Task generation (`tools/test-harness/src/kamerton_benchmark/learning/task_generation.py`) computes
`guess_loss`, `reference_loss` and the pass mark dynamically from `benchmarks/learning-task-settings.json`
and the pinned Fashion-MNIST archive (`tools/test-harness/src/kamerton_benchmark/learning/dataset_download.py`),
enforcing a minimum canonical CPU BF16 reference held-out accuracy of `{{fact:learning_min_accuracy_pct}}`
(`minimum_reference_accuracy = {{fact:learning_min_accuracy}}`). Observed canonical CPU BF16 outputs from
running `./kamerton bench learning prepare` against those pinned inputs are:

- Empirical class-prior baseline: `guess_loss = 2.300037` (11.04% empirical majority class vs
  10.00% uniform 10-class chance; step-0 initial weights reach 6.74%).
- `adamw32`: canonical BF16 reaches 77.64% top-1 accuracy (795 / 1,024, +67.64 pp over
  10.00% chance), `reference_loss = 0.579969`, pass mark 1.153325.
- `hybrid_blockwise_adamw8bit`: canonical BF16 reaches 76.76% top-1 accuracy (786 / 1,024,
  +66.76 pp over 10.00% chance), `reference_loss = 0.590305`, pass mark 1.160216.

The pass mark `<= (2 * reference_loss + guess_loss) / 3` is set by `threshold_margin` in
`benchmarks/learning-task-settings.json`. Generated `.tpk` batches, initial artifacts,
`workload.json`, `task.json`, `plan.json` and `route-status.json` stay gitignored under
`build/benchmarks/learning-task/`.

## Run one route's learning check

Run the task end-to-end on one registered route:

```sh
./kamerton bench learning run \
  --route dotnet-optimized \
  --cache /path/to/fashion-mnist \
  --lock /path/to/machine.lock \
  --run-id learning-dotnet-optimized-01 \
  --json
```

Pass `--optimizer hybrid_blockwise_adamw8bit` when checking routes with quantized 8-bit optimizer
state. For GPU routes, wrap the command with an OS-level lock wrapper (such as `flock`) on the
shared GPU lock file configured via `KAMERTON_GPU_AUTHORITY` (see [Sharing a GPU during checks](verification.html#sharing-a-gpu-during-checks)) so the shared
device lock is held continuously, and pass `--gpu-device-path` if the host exposes multiple DRM
cards. Routes that `measurement_routes` does not admit for `train` report `"not admitted"` with
their exact reason.

## Prepare all {{fact:route_count}} routes or inspect a pre-built plan

To pre-generate `task.json`, `plan.json` and `route-status.json` for every registered route before
checking individual cells:

```sh
./kamerton bench learning prepare \
  --cache /path/to/fashion-mnist \
  --lock /path/to/machine.lock \
  --all-routes \
  --json
```

To run a single already-prepared cell directly:

```sh
./kamerton bench learning check \
  --plan build/benchmarks/learning-task/plan.json \
  --cell learning-dotnet-optimized-adamw32 \
  --task build/benchmarks/learning-task/task.json \
  --lock /path/to/machine.lock \
  --run-id learning-dotnet-optimized-01 \
  --json
```

## Get the Fashion-MNIST data

Run this once, before `learning run` or `learning prepare`: both read the data from `--cache` and
never download it.

```sh
./kamerton bench learning download --cache /path/to/fashion-mnist --json
```
