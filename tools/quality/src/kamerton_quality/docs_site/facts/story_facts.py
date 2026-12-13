"""The film story's numbers, read from the reference implementation's recorded teaching run.

The teaching pages follow one tiny network through two fictional evenings. Every value comes
from ``data/reference-examples.json``, which ``make -C canonical-reference docs-examples-write``
records from the reference implementation itself and ``docs-examples-check`` recomputes. The
story's words (what the evenings and outputs mean) come from ``data/story.json``; its inputs
and targets must equal the recorded run's, so the words and the numbers cannot drift apart.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import cast

EXAMPLES = "tools/docs-site/data/reference-examples.json"
STORY = "tools/docs-site/data/story.json"
_BLOCK = "blocks.00000000"
# Forward stores the figures show, by the name the figures use.
_FORWARD = {
    "residual_stream": "input_projection",
    "normalized": f"{_BLOCK}.normalized",
    "up_projection": f"{_BLOCK}.up_projection",
    "gate_projection": f"{_BLOCK}.gate_projection",
    "gated_activation": f"{_BLOCK}.gated_activation",
    "block_delta": f"{_BLOCK}.block_delta",
    "next_residual_stream": f"{_BLOCK}.next_residual_stream",
    "final_normalized": "final_normalization",
    "output": "output_projection",
}
_STORY_ROWS = 2
_RUN = {"optimizer": "adamw32", "learning_rate": 0.01, "batch_size": _STORY_ROWS}

Matrix = list[list[float]]


def _object(value: object, what: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{EXAMPLES}: {what} is not an object")
    return cast(dict[str, object], value)


def _run(document: dict[str, object], mode: str) -> dict[str, object]:
    runs = document.get("graph_runs")
    if not isinstance(runs, list):
        raise ValueError(f"{EXAMPLES} has no graph runs")
    wanted = {**_RUN, "mode": mode}
    matches = [
        run
        for run in runs
        if isinstance(run, dict) and all(run.get(key) == value for key, value in wanted.items())
    ]
    if len(matches) != 1:
        raise ValueError(f"{EXAMPLES} lacks exactly one {mode} two-evening AdamW teaching run")
    return cast(dict[str, object], matches[0])


def _frames(run: dict[str, object], phase: str) -> dict[str, dict[str, object]]:
    frames = run.get("frames")
    if not isinstance(frames, list):
        raise ValueError(f"{EXAMPLES}: a teaching run has no recorded stores")
    return {
        str(frame["site"]): frame
        for frame in frames
        if isinstance(frame, dict) and frame.get("phase") == phase
    }


def _stored(frames: dict[str, dict[str, object]], site: str) -> object:
    if site not in frames:
        raise ValueError(f"{EXAMPLES}: the teaching run did not record {site}")
    return frames[site]["stored"]


def _matrix(value: object) -> Matrix:
    if not isinstance(value, list) or not all(isinstance(row, list) for row in value):
        raise ValueError(f"{EXAMPLES}: a recorded store is not a matrix")
    return [[float(item) for item in row] for row in value]


def _forward(run: dict[str, object]) -> dict[str, object]:
    frames = _frames(run, "forward")
    values: dict[str, object] = {name: _stored(frames, site) for name, site in _FORWARD.items()}
    residual = _matrix(values["residual_stream"])
    model = _object(run.get("model_configuration"), "model configuration")
    epsilon = float(cast(float, model["rms_epsilon"]))
    # Two statistics the stores imply but do not keep: computed in binary64 from the stored
    # operands, as the reference computes them.
    values["inverse_root_mean_square"] = [
        1.0 / math.sqrt(sum(item * item for item in row) / len(row) + epsilon) for row in residual
    ]
    gate = _matrix(values["gate_projection"])
    values["silu_gate"] = [[item / (1.0 + math.exp(-item)) for item in row] for row in gate]
    return values


def _gradient_site(name: str) -> str:
    owner, _, leaf = name.rpartition(".")
    if leaf == "normalization_scale":
        return (
            f"{owner}.normalization.scale_gradient"
            if owner != "final_normalization"
            else ("final_normalization.scale_gradient")
        )
    return f"{owner}.{leaf}_gradient"


def _training(run: dict[str, object], story: dict[str, object]) -> dict[str, object]:
    backward = _frames(run, "backward")
    initial = _object(run.get("initial_parameters"), "initial parameters")
    history = run.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError(f"{EXAMPLES}: the teaching run has no update history")
    first = _object(history[0], "first update")
    return {
        "tiny.input": _stored(_frames(run, "forward"), "input"),
        "tiny.target": _stored(backward, "target"),
        "story": story,
        "optimizer": run.get("optimizer_configuration"),
        "run.fp32.output": first.get("prediction"),
        "run.fp32.loss": _stored(backward, "loss"),
        "parameter_names": list(initial),
        "init": initial,
        "grad": {name: _stored(backward, _gradient_site(name)) for name in initial},
        "input_gradient": _stored(backward, "input_projection.input_gradient"),
        "adamw_step1": first.get("parameters_after"),
    }


def _story_words(root: Path, recorded: dict[str, object]) -> dict[str, object]:
    document = _object(json.loads((root / STORY).read_bytes()), "story")
    evenings = document.get("evenings")
    if not isinstance(evenings, list) or len(evenings) != _STORY_ROWS:
        raise ValueError(f"{STORY} must describe exactly the two recorded evenings")
    for field, key in (("input", "tiny.input"), ("target", "tiny.target")):
        told = [[float(item) for item in evening[field]] for evening in evenings]
        stored = _matrix(recorded[key])
        if any(
            abs(told_value - stored_value) > abs(stored_value) * 2.0**-23
            for told_row, stored_row in zip(told, stored, strict=True)
            for told_value, stored_value in zip(told_row, stored_row, strict=True)
        ):
            raise ValueError(f"{STORY} {field} values differ from the recorded teaching run")
    return {
        "title": document["title"],
        "status": document["status"],
        "rows": [evening["name"] for evening in evenings],
        "features": [
            feature["name"] for feature in cast(list[dict[str, str]], document["features"])
        ],
        "outputs": [output["name"] for output in cast(list[dict[str, str]], document["outputs"])],
        "rating_out_of_10": [evening["rating_out_of_10"] for evening in evenings],
    }


def story_facts(root: Path) -> dict[str, object]:
    """The figures' data (forward stores per mode, one training step) and the page facts."""
    document = _object(json.loads((root / EXAMPLES).read_bytes()), "teaching examples")
    fp32, bf16 = _run(document, "fp32"), _run(document, "bf16")
    training = _training(fp32, {})
    training["story"] = _story_words(root, training)
    initial = _object(training["init"], "initial parameters")
    weights = {
        "input_projection_weight": initial["input_projection.weight"],
        **{
            f"block0.{part}_weight": initial[f"{_BLOCK}.{part}.weight"]
            for part in ("up_projection", "gate_projection", "down_projection")
        },
    }
    model = _object(fp32.get("model_configuration"), "model configuration")
    parameter_count = sum(
        len(value) * (len(value[0]) if value and isinstance(value[0], list) else 1)
        for value in cast(dict[str, list[list[float]]], initial).values()
    )
    inputs = _matrix(training["tiny.input"])
    ratings = cast(dict[str, list[str]], training["story"])["rating_out_of_10"]
    scale = round(int(ratings[0]) / inputs[0][0])
    if any(
        abs(int(rating) / scale - row[0]) > 2.0**-20
        for rating, row in zip(ratings, inputs, strict=True)
    ):
        raise ValueError(f"{STORY} ratings do not match the recorded inputs")
    variants = {
        str(run["optimizer"]): run.get("optimizer_configuration")
        for run in cast(list[dict[str, object]], document["graph_runs"])
        if run.get("mode") == "fp32"
        and run.get("batch_size") == _STORY_ROWS
        and run.get("learning_rate") == _RUN["learning_rate"]
    }
    muon = _object(document.get("muon"), "Muon example")
    return {
        "optimizers": variants,
        "muon": {
            "variants": sorted(name for name in variants if name.startswith("muon_")),
            "coefficients": muon["coefficients"],
            "iterations": len(cast(list[object], muon["frames"])) - 1,
        },
        "rows": len(inputs),
        "score_count": len(inputs) * cast(int, model["output_width"]),
        # Per row, a block caches its incoming and outgoing stream and the normalized values
        # (model width each), and its up, gate and gated values (intermediate width each).
        "cache_total": len(inputs)
        * (1 + 3 * (cast(int, model["model_width"]) + cast(int, model["intermediate_width"]))),
        "cache_numbers_per_block": len(inputs)
        * 3
        * (cast(int, model["model_width"]) + cast(int, model["intermediate_width"])),
        "rating_scale": scale,
        "matrix_numbers": cast(int, model["model_width"]) * cast(int, model["input_width"]),
        "forward": {"fp32": _forward(fp32), "bf16": _forward(bf16)},
        "train": training,
        "weights": weights,
        "model": model,
        "parameter_count": parameter_count,
        "tensor_count": len(initial),
        "seed": fp32.get("seed"),
    }


_PART_NAMES = {
    "input_projection.weight": ("Input projection", r"W_{\mathrm{in}}"),
    "normalization_scale": ("normalization scale", "s"),
    "up_projection.weight": ("up projection", r"W_{\mathrm{up}}"),
    "gate_projection.weight": ("gate projection", r"W_{\mathrm{gate}}"),
    "down_projection.weight": ("down projection", r"W_{\mathrm{down}}"),
    "final_normalization.normalization_scale": ("Final normalization scale", ""),
    "output_projection.weight": ("Output projection", r"W_{\mathrm{out}}"),
    "output_projection.bias": ("Output bias", r"b_{\mathrm{out}}"),
}


def _label(name: str) -> tuple[str, str]:
    if name in _PART_NAMES:
        return _PART_NAMES[name]
    _, block, part = name.split(".", 2)
    label, symbol = _PART_NAMES[part]
    return f"Block {int(block) + 1} {label}", symbol


def parameter_table(story: dict[str, object]) -> str:
    """Every tensor of the tiny network, its shape, its size and how it starts."""
    initial = cast(dict[str, list[object]], cast(dict[str, object], story["train"])["init"])
    rows = []
    for name, value in initial.items():
        label, symbol = _label(name)
        matrix = bool(value) and isinstance(value[0], list)
        flat = (
            [item for row in value for item in cast(list[float], row)]
            if matrix
            else cast(list[float], value)
        )
        shape = (
            f"[{len(value)} \u00d7 {len(cast(list[float], value[0]))}]"
            if matrix
            else f"[{len(value)}]"
        )
        starts = f"{flat[0]:g}" if len(set(flat)) == 1 else "random"
        tex = f' <span class="tex">{symbol}</span>' if symbol else ""
        rows.append(
            f"<tr><td>{label}{tex}</td><td>{shape}</td><td>{len(flat)}</td><td>{starts}</td></tr>"
        )
    total = (
        f"<tr><td><strong>Total</strong></td><td>{len(initial)} tensors</td>"
        f"<td><strong>{story['parameter_count']}</strong></td><td></td></tr>"
    )
    head = "<tr><th>Tensor</th><th>Shape</th><th>Numbers</th><th>Starts as</th></tr>"
    return f"<table><thead>{head}</thead><tbody>{''.join(rows)}{total}</tbody></table>"
