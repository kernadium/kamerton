"""Exercise Mojo's production parser/guard on every fresh routine-build object.

This host-only test consumes the existing Release output, not a stored receipt,
and never executes its GPU kernels. Raw objects and complete decoder outputs
remain in a unique run directory for inspection. No candidate is admitted.
"""

import argparse
import hashlib
import json
import re
import resource
import subprocess
from functools import partial
from pathlib import Path

# Reuse the ordinary 128MiB output-file bound, below any stricter inherited
# limit. One retained run gets at most two application-snapshot extents (512MiB):
# room for extracted objects plus decoder text, not a numerical/capability law.
_MAXIMUM_OUTPUT_BYTES = 128 * 1024 * 1024
_MAXIMUM_APPLICATION_BYTES = 256 * 1024 * 1024
_MAXIMUM_RETAINED_BYTES = 2 * _MAXIMUM_APPLICATION_BYTES
_OUTPUT_STREAM_COUNT = 2  # stdout and stderr share the remaining retained budget.


def _decode_refusal(message: str) -> RuntimeError:
    return RuntimeError(
        message
        + ". Complete current-object decoding and bounded evidence retention are non-waivable: "
        "inspect the retained output/stderr, repair the decoder/format or resource problem, "
        "then rerun in an approved resource slot. Do not suppress diagnostics, truncate reports, "
        "drop objects or substitute a historical receipt."
    )


def _require_retained_budget(output: Path, additional_bytes: int = 0) -> int:
    retained = sum(path.stat().st_size for path in output.iterdir())
    if retained + additional_bytes > _MAXIMUM_RETAINED_BYTES:
        raise _decode_refusal("current-object retained evidence exceeds the 512MiB run bound")
    return _MAXIMUM_RETAINED_BYTES - retained


def _limit_child_output(remaining_per_file: int) -> None:
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    limits = [limit for limit in (soft, hard) if limit != resource.RLIM_INFINITY]
    cap = min([_MAXIMUM_OUTPUT_BYTES, remaining_per_file, *limits])
    resource.setrlimit(resource.RLIMIT_FSIZE, (cap, cap))


def _run(arguments: list[str], output: Path, name: str) -> bytes:
    remaining = _require_retained_budget(output)
    if remaining < _OUTPUT_STREAM_COUNT:
        raise _decode_refusal("current-object retained evidence has no remaining output budget")
    stdout_path, stderr_path = output / name, output / (name + ".stderr")
    # Successful runs retain complete stdout/stderr in bounded regular files.
    # Interrupted writes remain failed evidence, never a successful truncation.
    with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
        result = subprocess.run(
            arguments,
            stdout=stdout,
            stderr=stderr,
            check=False,
            timeout=60,
            preexec_fn=partial(_limit_child_output, remaining // _OUTPUT_STREAM_COUNT),
        )
    _require_retained_budget(output)
    stdout_bytes, stderr_bytes = stdout_path.read_bytes(), stderr_path.read_bytes()
    if result.returncode != 0:
        raise _decode_refusal(
            f"compiled-object control failed ({result.returncode}): {arguments!r}\n"
            + f"Retained output: {stdout_path}; retained stderr: {stderr_path}"
        )
    if stderr_bytes:
        # Decoder diagnostics are not classified as harmless warnings. Refuse
        # conservatively rather than allowing a partial decode to certify non-use.
        raise _decode_refusal(f"compiled-object control emitted diagnostics: {stderr_path}")
    return stdout_bytes


def check_current_objects(control: Path, image: Path, objdump: Path, output: Path) -> None:
    """Join every production-parser extent to its real bytes and actual decode."""
    # Record actual provenance, not an arbitrary equality pin to the developer's
    # installed version. Supported format/completeness is checked on real bytes.
    _run([str(objdump), "--version"], output, "objdump-version.txt")
    print("current_object_decoder", str(objdump), "version_file", output / "objdump-version.txt")
    if image.stat().st_size > _MAXIMUM_APPLICATION_BYTES:
        raise _decode_refusal("current routine-build image exceeds the 256MiB snapshot bound")
    image_bytes = image.read_bytes()
    facts_bytes = _run([str(control), "inspect", str(image)], output, "observed-image.json")
    facts = json.loads(facts_bytes)
    if facts["application_sha256"] != hashlib.sha256(image_bytes).hexdigest():
        raise _decode_refusal("current routine-build image changed during object observation")
    objects = facts["consumed_gpu_objects"]
    if not objects:
        raise _decode_refusal("current routine-build image exposed no real GPU objects")
    outcomes = []
    for index, row in enumerate(objects):
        start, extent = int(row["offset"]), int(row["byte_count"])
        payload = image_bytes[start : start + extent]
        if len(payload) != extent or hashlib.sha256(payload).hexdigest() != row["sha256"]:
            raise _decode_refusal(
                f"current object bytes differ from production observation: {index}"
            )
        object_path = output / f"object-{index:04d}.co"
        report_path = output / f"object-{index:04d}.objdump.txt"
        _require_retained_budget(output, len(payload))
        with object_path.open("xb") as stream:
            stream.write(payload)
        report = _run([str(objdump), "--disassemble", str(object_path)], output, report_path.name)
        # An empty .text header is not a real instruction-decode positive.
        if not re.search(rb"\b[sv]_[a-z][a-z0-9_]*\b", report):
            raise _decode_refusal(f"real GPU object has no decoded instructions: {index}")
        outcomes.append(
            _run(
                [str(control), "decode", str(report_path)], output, f"object-{index:04d}.guard.txt"
            )
            .decode()
            .strip()
        )
    if image.read_bytes() != image_bytes:
        raise _decode_refusal("routine-build image changed before all object controls joined")
    if not any("non_use=decode_only" in outcome for outcome in outcomes):
        raise _decode_refusal("no complete real scalar-object decode reached the non-matrix guard")
    print(
        f"real_current_gpu_object_decodes={len(outcomes)} "
        "execution=NoEvidence candidate_admission=none"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--objdump", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    check_current_objects(
        arguments.control.resolve(strict=True),
        arguments.image.resolve(strict=True),
        arguments.objdump.resolve(strict=True),
        arguments.output.resolve(strict=True),
    )


if __name__ == "__main__":
    main()
