"""Existing synthetic ordinary receipts behind a fake load-once process, not engine math."""

from __future__ import annotations

import hashlib
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from benchmark_train_support import _ORDINARY_TEMPLATE, create_training_repository
from kamerton_benchmark.jsonio import (
    JsonObject,
    canonical_json_bytes,
    descriptor_identity,
    sha256_bytes,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.ordinary.ordinary_requests import initialization_outputs, output_declaration
from kamerton_benchmark.runtime.source_binding import (
    SOURCE_BINDING_ARTIFACT_PATH,
    SOURCE_BINDING_REFERENCE_VARIABLE,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.session_client import SessionDeclaration
from kamerton_benchmark.supervision.session_evidence import ExchangeBytes, SessionEvidenceWriter
from kamerton_benchmark.supervision.worker import WorkerClient
from ordinary_preparation_support import prepare_sample, prepare_training, tiny_profile_reference

SOURCE_BINDING: JsonObject = {
    "source_tree": "17" * 20,
    "source_commit": None,
    "source_object_format": "sha1",
    "source_input_paths": ["synthetic-only-input"],
    "spec_versions": {"test-only-spec": "1"},
    "file_format_versions": {"test-only-format": "1"},
    "protocol_versions": {"test-only-protocol": "1"},
}
_DELAY_SECONDS = 0.12
_STDERR_BYTES = 256 << 10


def fake_session_source(
    original: str, behavior: str, source_binding: JsonObject | None = None
) -> str:
    ordinary = (
        _ORDINARY_TEMPLATE.replace("__INIT_OUTPUT_DECLARATIONS__", repr(initialization_outputs()))
        .replace(
            "__TRAIN_OUTPUT_DECLARATIONS__",
            repr(
                [
                    output_declaration("next_" + role)
                    for role in (
                        "parameters",
                        "optimizer_state_tensorpack",
                        "optimizer_state",
                        "neuron_reset_ledger",
                    )
                ]
            ),
        )
        .replace("    sys.exit(0)", "")
    )
    return _SESSION_TEMPLATE.format(
        python=os.fspath(Path(sys.executable)),
        original=original,
        ordinary=ordinary,
        behavior=behavior,
        source_binding=source_binding,
        source_variable=SOURCE_BINDING_REFERENCE_VARIABLE,
        source_artifact=SOURCE_BINDING_ARTIFACT_PATH,
        delay=_DELAY_SECONDS,
        stderr_bytes=_STDERR_BYTES,
    )


_SESSION_TEMPLATE = """#!{python}
import sys,os,json,hashlib,time
from pathlib import Path
if "--session" not in sys.argv:
    exec({original!r})
    raise SystemExit(0)
from kamerton_benchmark.ordinary.ordinary_session import (
    decode_body,encode_frame,received_open_request)
from kamerton_benchmark.jsonio import canonical_json_bytes as encode
reference=json.loads(os.environ[{source_variable!r}])
source_path=Path({source_artifact!r})
if reference["path"]!={source_artifact!r} or source_path.is_symlink(): raise SystemExit(2)
source_bytes=source_path.read_bytes()
if (reference["byte_count"]!=len(source_bytes)
    or reference["sha256"]!=hashlib.sha256(source_bytes).hexdigest()): raise SystemExit(2)
source_projection=json.loads(source_bytes)
if (({source_binding!r} is not None and source_projection!={source_binding!r})
    or source_bytes!=encode(source_projection)): raise SystemExit(2)
wire_in=os.fdopen(os.dup(0),"rb",buffering=0)
wire_out=os.fdopen(os.dup(1),"wb",buffering=0)
os.dup2(2,1)
def receive():
    prefix=wire_in.read(4)
    if len(prefix)!=4: raise SystemExit(2)
    size=int.from_bytes(prefix,"big")
    body=b""
    while len(body)<size:
        chunk=wire_in.read(size-len(body))
        if not chunk: raise SystemExit(2)
        body+=chunk
    return body
def reply(value):
    wire_out.write(encode_frame(encode(value)))
body=receive()
opening,request_bytes=received_open_request(body)
request=opening["request"]
nonce=opening["session_id"]
limit=opening["session_work_limit"]
if {behavior!r}=="stderr":
    os.write(1,b"x"*{stderr_bytes})
if {behavior!r}=="unframed":
    wire_out.write(b"unframed library output")
    wire_in.read()
    raise SystemExit(2)
reply({{"kind":"ready","sequence":0,"session_id":nonce,
       "initial_request_sha256":hashlib.sha256(request_bytes).hexdigest(),
       "source_binding":source_projection,"session_work_limit":limit}})
completed=0
for ordinal in range(1,100):
    command=decode_body(receive())
    sequence=command["sequence"]
    if sequence!=ordinal: raise SystemExit(2)
    if command["kind"]=="empty":
        reply({{"kind":"empty","sequence":sequence,"session_id":nonce}})
    elif command["kind"]=="run":
        if {behavior!r}=="fail" and completed:
            raise SystemExit(3)
        if {behavior!r}=="slow": time.sleep({delay})
        completed+=command["work_count"]
        reply({{"kind":"completed","sequence":sequence,"session_id":nonce,
               "completed_work":command["work_count"],"completed_total_work":completed}})
    elif command["kind"]=="finish":
        if completed!=limit: raise SystemExit(2)
        if {behavior!r}=="finish_eof" and wire_in.read(1)!=b"": raise SystemExit(2)
        report_path=Path("outputs/report.json")
        exec({ordinary!r})
        payload=report_path.read_bytes()
        reply({{"kind":"finished","sequence":sequence,"session_id":nonce,
               "completed_total_work":completed,
               "report":{{"name":"report","contract_id":request["contract_id"],
                         "media_type":"application/json","path":"outputs/report.json",
                         "byte_count":str(len(payload)),
                         "sha256":hashlib.sha256(payload).hexdigest()}}}})
        raise SystemExit(0)
    else: raise SystemExit(2)
raise SystemExit(2)
"""


@contextmanager
def session_fixture(
    root: Path,
    behavior: str,
    *,
    source_binding: JsonObject | None = None,
    materialize_source: bool = True,
) -> Iterator[tuple[WorkerClient, SessionDeclaration, Path]]:
    source_parent = root / "synthetic-source"
    source_parent.mkdir()
    fake = create_training_repository(source_parent)
    executable = (
        fake.root
        / "build/dotnet/bin/Kamerton.Educational.Runner/Release/net11.0"
        / "kamerton-engine-dotnet_educational"
    )
    source_binding = SOURCE_BINDING if source_binding is None else source_binding
    executable.write_text(
        fake_session_source(executable.read_text(), behavior, source_binding), encoding="utf-8"
    )
    executable.chmod(0o755)
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    _count, digest = descriptor_identity(descriptor)
    store = FileStore(root / "state")
    bundle = store.create_directory(Path("session-control"))
    cell = load_plan(fake.root, fake.plan).cells[0]
    try:
        with pytest.MonkeyPatch.context() as environment:
            environment.setenv("FAKE_BENCH_LOG", os.fspath(fake.log))
            with WorkerClient(descriptor, digest, bundle, measure=False) as client:
                client.disable_utilization_for_qualification()
                prepare_training(
                    fake.root,
                    store,
                    bundle,
                    replace(cell, training_profile=tiny_profile_reference(fake.root)),
                    client,
                )
                work = store.create_directory(Path("session-control/ordinary/outputs")).parent
                prepare_sample(
                    store,
                    bundle,
                    work,
                    cell,
                    ("request-" + hashlib.sha256(behavior.encode()).hexdigest(), "B"),
                )
                payload = canonical_json_bytes(source_binding)
                reference: JsonObject = {
                    "path": "source-binding.json",
                    "byte_count": len(payload),
                    "sha256": sha256_bytes(payload),
                }
                if materialize_source:
                    store.create_once_json(work / "source-binding.json", source_binding)
                yield (
                    client,
                    SessionDeclaration("ordinary", "train", 5, 2, source_binding, reference),
                    work,
                )
    finally:
        store.close()
        os.close(descriptor)


def retain_exchanges(directory: Path, exchanges: list[tuple[ExchangeBytes, JsonObject]]) -> None:
    """Retain authored exchanges through the worker's own evidence writer, then seal them."""
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    writer = SessionEvidenceWriter(descriptor)
    try:
        for channels, record in exchanges:
            writer.append(channels, record)
    finally:
        writer.close()
        os.close(descriptor)
