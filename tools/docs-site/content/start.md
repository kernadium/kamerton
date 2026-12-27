{"title":"Run your first inference","summary":"Build one engine with the front door, then run one input through the network and read the output it prints."}
---
# Build and inspect

From the repository root:

```sh
./kamerton list --engine rust_educational --json
./kamerton doctor --engine rust_educational
./kamerton setup --engine rust_educational
./kamerton build --engine rust_educational
./kamerton test --engine rust_educational
```

`list` gives the exact current native commands, SDK pins and source closure.
`doctor` inspects prerequisites. `setup` explicitly downloads missing dependencies. `test` also
needs the [stored answers](install.html#stored-answers), a separate download: set
`KAMERTON_ANSWERS_ROOT` before `build`.
Builds and tests use the resulting pinned inputs offline. Do not replace a missing SDK
or runtime with another installation and relabel its results.

## Choose an engine

The [engine index](engines.html) is generated directly from the engine registry. Each engine
page gives its own native front-door selection.

## Run your first inference

This example runs the Rust educational engine on a Linux x86-64 CPU. It creates weights
from an explicit seed, passes one input row through the network, and displays two output
values. The weights are **untrained**: those values are not class probabilities or useful
learned predictions. This is actual engine execution, not an expected-answer replay,
benchmark, training exercise or numerical qualification.

Complete the prerequisites, `setup` and `build` above first. Where the build needs the
separately supplied current answer archive, follow the repository README's checksum,
extraction and `KAMERTON_ANSWERS_ROOT` instructions **before building**. Do not generate
replacement answers. The example itself authors its seed and input, not conformance answers.

The front door prepares the pinned Python {{fact:tool.python}} host-tool environment at `.venv`. The Python
below uses that interpreter, its installed JSON dependencies and the checkout's
request/TensorPack helpers; it does not embed Python in the Rust engine. Run from the
repository root in Bash, keeping the same directory throughout:

```sh
export PYTHONPATH="$PWD/canonical-reference/src:$PWD/canonical-reference:$PWD/tools/test-harness/src"
test -x .venv/bin/python
test -x build/rust/x86_64-unknown-linux-gnu/release/kamerton-engine-rust_educational
```

The model is tiny, with one residual block and output bias enabled; its widths and RMS
epsilon are the values in the `model` record of the script below. Its batch contains just one
row, the two values written in the script. The selected route stores master parameters and accumulates in FP32,
but computes and stores graph values in BF16. Its ordinary input file contains FP32 values;
the engine performs the required BF16 conversions. There is no optimizer, target or loss.

The block below is copyable as one command. It creates `build/first-inference` exclusively:
if that directory already exists, keep its results and choose a different final directory
name in the block. Outputs are create-once; rerunning must not overwrite an existing run.

```sh
.venv/bin/python - <<'PY'
import hashlib
import struct
import subprocess
from dataclasses import asdict
from pathlib import Path

from kamerton_benchmark.jsonio import canonical_json_bytes
from kamerton_benchmark.ordinary.ordinary_requests import (
    artifact_reference,
    ordinary_request,
    output_declaration,
)
from kamerton_canonical.runner.protocol.report_records import deserialize_report
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    decode_tensorpack,
    encode_tensorpack,
)

repository = Path.cwd().resolve()
example_directory = repository / "build/first-inference"
if (repository / "build").is_symlink() or example_directory.is_symlink():
    raise RuntimeError("Example directories must not be symlinks")
example_directory.mkdir(parents=True, exist_ok=False)
executable = Path(
    "build/rust/x86_64-unknown-linux-gnu/release/kamerton-engine-rust_educational"
).resolve(strict=True)
execution = {
    "engine_id": "rust_educational",
    "backend_id": "cpu_scalar",
    "provider_id": "project_owned_scalar",
    "configuration_id": "rust_educational_cpu_scalar_bf16",
    "target_id": "cpu",
    "device_id": "host_cpu",
    "master_dtype": "fp32",
    "compute_dtype": "bf16",
    "accumulation_dtype": "fp32",
    "storage_dtype": "bf16",
    "materialization_permission": "forbid",
}
model = {
    "input_width": 2,
    "model_width": 2,
    "intermediate_width": 3,
    "block_count": 1,
    "output_width": 2,
    "output_bias": True,
    "rms_epsilon": 0.25,
}
configuration = {
    "contract_id": "kamerton:configuration:1.0",
    "model_configuration": model,
    "workload_configuration": None,
    "optimizer_configuration": None,
    "execution_configuration": execution,
}
tensorpack_contract = "kamerton:tensorpack:1.0"
tensorpack_media = "application/vnd.kamerton.tensorpack.v1"


def run_request(verb, selected_configuration, input_artifacts, output_names):
    request_directory = example_directory / verb
    (request_directory / "inputs").mkdir(parents=True)
    (request_directory / "outputs").mkdir()
    references = []
    for name, payload, contract, media in input_artifacts:
        relative_path = "inputs/" + name
        with (request_directory / relative_path).open("xb") as destination:
            destination.write(payload)
        references.append(artifact_reference(name, relative_path, payload, contract, media))
    declarations = [output_declaration(name) for name in output_names]
    request = ordinary_request(
        "first-inference-" + verb,
        verb,
        execution,
        selected_configuration,
        (references, declarations),
    )
    request_payload = canonical_json_bytes(request)
    request_path = request_directory / "request.json"
    request_path.write_bytes(request_payload)
    report_path = request_directory / "outputs/report.json"
    command = [str(executable), verb, "--request", str(request_path), "--report", str(report_path)]
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    report = deserialize_report(report_path.read_bytes())
    if (
        report.status != "success"
        or report.exit_code != 0
        or report.request_id != request["request_id"]
        or report.verb != verb
        or report.request_sha256 != hashlib.sha256(request_payload).hexdigest()
        or asdict(report.requested_execution) != execution
        or asdict(report.resolved_execution) != execution
    ):
        raise RuntimeError("Engine report did not confirm this exact successful request")
    expected = {entry["name"]: entry for entry in declarations}
    if {reference.name for reference in report.outputs} != set(expected):
        raise RuntimeError("Reported output roles differ")
    verified_outputs = {}
    for reference in report.outputs:
        declaration = expected[reference.name]
        if (
            reference.path != declaration["path"]
            or reference.contract_id != declaration["contract_id"]
            or reference.media_type != declaration["media_type"]
        ):
            raise RuntimeError("Reported output declaration differs")
        payload = (request_directory / declaration["path"]).read_bytes()
        if (
            str(len(payload)) != reference.byte_count
            or hashlib.sha256(payload).hexdigest() != reference.sha256
        ):
            raise RuntimeError("Output bytes differ from their report")
        verified_outputs[reference.name] = (payload, reference.sha256)
    print(verb + ": success; report and output identities checked")
    return verified_outputs


seed_payload = canonical_json_bytes({"parameter_seed": "0x0000000000000123"})
initial_outputs = run_request(
    "init",
    configuration,
    [("initialization_input", seed_payload, "kamerton:engine_protocol:1.0", "application/json")],
    ["initial_parameters", "initialization_record"],
)
input_payload = encode_tensorpack(
    [
        TensorRecord(
            name="input", dtype=TensorDType.FP32, shape=(1, 2),
            payload=struct.pack("<ff", 1.0, -0.5),
        )
    ]
)
forward_configuration = {
    **configuration,
    "workload_configuration": {"batch_size": 1, "loss_identity": None},
}
forward_outputs = run_request(
    "forward",
    forward_configuration,
    [
        ("parameters", initial_outputs["initial_parameters"][0], tensorpack_contract, tensorpack_media),
        ("input", input_payload, tensorpack_contract, tensorpack_media),
    ],
    ["output"],
)
output_payload, output_digest = forward_outputs["output"]
budget = TensorPackResourceBudget(
    maximum_file_byte_count=1024 * 1024,
    maximum_tensor_count=1,
    maximum_total_payload_byte_count=1024 * 1024,
)
records = decode_tensorpack(output_payload, expected_sha256=output_digest, resource_budget=budget)
if len(records) != 1:
    raise RuntimeError("Expected one output tensor")
output = records[0]
if output.name != "output" or output.shape != (1, 2) or output.dtype != TensorDType.BF16:
    raise RuntimeError("Output tensor descriptor differs")
# BF16 bits occupy the high half of an FP32 value; this only displays stored output.
values = [
    struct.unpack("<f", struct.pack("<I", word << 16))[0]
    for (word,) in struct.iter_unpack("<H", output.payload)
]
print("output shape:", output.shape, "dtype:", output.dtype.name, "values:", values)
print("Retained requests, input bytes, outputs and reports:", example_directory)
PY
```

Each invocation uses the engine command form:
`EXECUTABLE init|forward --request REQUEST --report REPORT`. Input and output paths
inside a request are relative to that request's directory, not your shell directory.
The helper computes byte counts and SHA-256 hashes from actual input bytes; no placeholder
identities are supplied. `init` publishes only the parameters and their initialization record,
not training state. `forward` receives exactly those verified parameter bytes and the input.

Successful output includes `init: success`, `forward: success` and a BF16 tensor of shape
`(1, 2)` with two displayed values. The program checks each successful report and its request
binding before reading result bytes, then checks their declared sizes and hashes. The strict
TensorPack reader also checks the output's format and CRC. The displayed numbers are not an
independent mathematical oracle, a portability promise or an accuracy score.

If an invocation fails, the command stops instead of using partial outputs. Inspect its
`outputs/report.json` if present; a missing executable, invalid input, unsupported route,
nonfinite value or refused capability is not success. Keep failed-run files for diagnosis,
correct the stated cause, and use a fresh example directory. Do not substitute another
engine or precision and label it as this route. No data is downloaded by this example.

## Run a scoped check

```sh
./kamerton check --engine rust_educational --comparison-ref YOUR_BASE
./kamerton check --generated
```

These are development checks, not release validation. Missing tools, runtime observations,
device prerequisites or numerical evidence must remain explicit failures or limitations.
The selected checks and their reports, not this website, determine what actually passed.

## Run integrated verification

```sh
./kamerton check --changed --comparison-ref YOUR_BASE --development-output build/development-check
./kamerton check --full --comparison-ref YOUR_BASE --release-output build/release-check
```

Use a fresh contained `build/` output directory for each attempt. `--changed` calls the
development workflow; optional `--development-state build/development-passes.json` retains and
authenticates unchanged language passes. Without that state, every language needs a current result.
`--full` calls the release workflow: fresh coverage and ordinary checks, without reusing
development PASS state. Approved equivalent tests may reuse the same run's coverage results only
when source, configuration and runtime match; otherwise the ordinary test runs.

Integrated checks reject engine/family/route filters and contradictory state/output options.
Their report remains a failure if required tools, answers, runtime observations or hardware are
unavailable. A passing software check does not itself supply missing numerical qualification.
`clean` remains unavailable and removes nothing.
