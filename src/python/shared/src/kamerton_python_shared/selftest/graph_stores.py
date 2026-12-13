"""Project the retained selftest case1a forward stores; no tensor arithmetic."""

from dataclasses import replace

from kamerton_canonical.tensorpack import TensorRecord


def project_selftest_forward(
    records: tuple[TensorRecord, ...], loss_identity: str
) -> tuple[TensorRecord, ...]:
    """The two-block retained case fixes these roles, never the candidate capture."""
    if loss_identity not in ("mean_squared_error", "softmax_cross_entropy"):
        raise ValueError("selftest graph requires its declared selected-loss role")
    output_name = "prediction" if loss_identity == "mean_squared_error" else "logits"
    selected = {
        "activation_cache.blocks.00000000.next_residual_stream": (
            "blocks.00000000.next_residual_stream"
        ),
        "activation_cache.blocks.00000001.next_residual_stream": (
            "blocks.00000001.next_residual_stream"
        ),
        "activation_cache.output_projection": output_name,
    }
    forward = tuple(
        replace(record, name=selected[record.name]) for record in records if record.name in selected
    )
    if len(forward) != len(selected) or {record.name for record in forward} != set(
        selected.values()
    ):
        raise ValueError(
            "ordinary forward did not capture the complete required selftest store inventory"
        )
    return forward
