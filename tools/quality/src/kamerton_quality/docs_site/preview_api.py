"""Read-only bounded localhost reference queries for interactive educational controls."""

from __future__ import annotations

import http.server
import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, urlsplit

from kamerton_benchmark.jsonio import JsonObject
from kamerton_canonical.configuration import OptimizerVariant
from kamerton_canonical.data_type import NumericMode
from kamerton_canonical.errors import CanonicalReferenceError

from .explorations import landscape, learning_map
from .photo_assets import PHOTO_FOLDER
from .reference_examples import graph_run, starting_weights

_MODES = ("fp32", "bf16")
_VARIANTS = ("adamw32", "hybrid_blockwise_adamw8bit", "muon_hybrid32", "muon_hybrid_blockwise8bit")
_UINT64_MAXIMUM = (1 << 64) - 1
_MAXIMUM_QUERY_CHARACTERS = 2048
_MAXIMUM_EXAMPLE_RATE = 0.1
_MAXIMUM_DIP_DEPTH = 2
_MINIMUM_DIP_WIDTH = 0.25
_MAXIMUM_DIP_WIDTH = 3
# Only the preview server offers the local reference service; the built site never fetches.
SERVICE_PATH = "/__preview/service.js"
SERVICE_SCRIPT = b"""window.KAMERTON_PREVIEW = {
  async query(query) {
    const response = await fetch('/api/example?' + query);
    if (!response.ok) throw new Error('The local reference query was refused or is unavailable');
    return response.json();
  },
};
"""
SERVICE_TAG = b'<script src="/__preview/service.js"></script>'
_PHOTO_WORKER_POLICIES = {
    f"/{PHOTO_FOLDER}/worker.mjs": "script-src 'self' 'wasm-unsafe-eval'; connect-src 'none'",
    f"/{PHOTO_FOLDER}/engine-loader.mjs": "script-src 'self'; connect-src 'self'",
    f"/{PHOTO_FOLDER}/picture-sources.mjs": "script-src 'self'; connect-src https://upload.wikimedia.org",
}


def with_service(page: bytes) -> bytes:
    """A built page with the preview-only service script added before its other scripts."""
    marker = b'<script src="assets/data/'
    if marker not in page:
        raise ValueError("a built page has no data script to precede")
    return page.replace(marker, SERVICE_TAG + b"\n" + marker, 1)


def _explore(query: Mapping[str, list[str]], operation: str) -> JsonObject:
    expected = {"operation", "optimizer", "rate"}
    if operation == "landscape":
        expected |= {"depth", "width"}
    if set(query) != expected:
        raise ValueError("exploration query fields differ")
    variant, rate = query["optimizer"][0], float(query["rate"][0])
    if variant not in _VARIANTS or not 0 < rate <= _MAXIMUM_EXAMPLE_RATE:
        raise ValueError("exploration settings are outside the explicit bounds")
    if operation == "learning-map":
        return learning_map(cast(OptimizerVariant, variant), rate)
    depth, width = float(query["depth"][0]), float(query["width"][0])
    if (
        not 0 <= depth <= _MAXIMUM_DIP_DEPTH
        or not _MINIMUM_DIP_WIDTH <= width <= _MAXIMUM_DIP_WIDTH
    ):
        raise ValueError("artificial dip is outside the explicit illustration bounds")
    return landscape(cast(OptimizerVariant, variant), rate, depth, width)


def answer_query(query: Mapping[str, list[str]]) -> JsonObject:
    if any(len(values) != 1 for values in query.values()):
        raise ValueError("query fields must occur once")
    operation = query.get("operation", [""])[0]
    if operation in ("landscape", "learning-map"):
        return _explore(query, operation)
    if operation == "initialization":
        if set(query) != {"operation", "seed"}:
            raise ValueError("initialization requires only its seed")
        text = query["seed"][0]
        seed = int(text, 16 if text.startswith("0x") else 10)
        if not 0 <= seed <= _UINT64_MAXIMUM:
            raise ValueError("seed is outside uint64")
        return starting_weights(seed)
    if operation == "graph":
        if set(query) != {"operation", "mode", "optimizer", "rate", "batch"}:
            raise ValueError("graph query fields differ")
        mode, variant = query["mode"][0], query["optimizer"][0]
        rate, batch = float(query["rate"][0]), int(query["batch"][0])
        if (
            mode not in _MODES
            or variant not in _VARIANTS
            or not 0 < rate <= _MAXIMUM_EXAMPLE_RATE
            or batch not in (1, 2)
        ):
            raise ValueError("graph query is outside the explicit tiny example bounds")
        return graph_run(cast(NumericMode, mode), cast(OptimizerVariant, variant), rate, batch)
    raise ValueError("unknown educational operation")


class DocumentationHandler(http.server.SimpleHTTPRequestHandler):
    """Serve only the generated artifact and fixed, read-only reference operations."""

    def end_headers(self) -> None:
        policy = _PHOTO_WORKER_POLICIES.get(urlsplit(self.path).path)
        if policy is not None:
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; " + policy,
            )
        super().end_headers()

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.path.startswith(f"/{PHOTO_FOLDER}/"):
            # The self-contained experiment does not use the reference query service.
            super().do_GET()
            return
        if parsed.path == SERVICE_PATH:
            self._send(200, "text/javascript; charset=utf-8", SERVICE_SCRIPT)
            return
        if parsed.path.endswith(".html") or parsed.path == "/":
            page = Path(self.directory) / (parsed.path.lstrip("/") or "index.html")
            if page.is_file() and page.resolve().is_relative_to(Path(self.directory).resolve()):
                self._send(200, "text/html; charset=utf-8", with_service(page.read_bytes()))
                return
        if parsed.path != "/api/example":
            super().do_GET()
            return
        try:
            if len(self.path) > _MAXIMUM_QUERY_CHARACTERS:
                raise ValueError("query is too long")
            answer = answer_query(
                parse_qs(
                    parsed.query, keep_blank_values=True, strict_parsing=True, max_num_fields=8
                )
            )
            self._reply(200, answer)
        except ValueError, TypeError, OverflowError:
            self._reply(
                400, {"status": "unavailable", "reason": "invalid_bounded_educational_query"}
            )
        except CanonicalReferenceError as error:
            self.log_error("Canonical educational example failed: %s", error)
            self._reply(500, {"status": "failed", "reason": "canonical_example_failed"})

    def _reply(self, status: int, document: JsonObject) -> None:
        payload = json.dumps(document, allow_nan=False, separators=(",", ":")).encode()
        self._send(status, "application/json; charset=utf-8", payload)

    def _send(self, status: int, content_type: str, payload: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
