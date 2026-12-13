"""Admit only the persisted AdamW32 storage a new native optimizer represents."""

from kamerton_canonical.configuration import ModelConfiguration
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_python_shared.host_capacity import query_host_limit, require_host_capacity
from kamerton_python_shared.optimizer.state.initial_storage import fresh_adamw_layout
from kamerton_python_shared.optimizer.state.inventory import require_initial_storage_patterns

from .request_admission import ReadSource, read_pack


def require_fresh_adamw_pack(
    model: ModelConfiguration, reference: RequestArtifactReference, read: ReadSource
) -> None:
    """Check the complete typed inventory, including +0 moments, +1 products and zero count."""
    specs, budget = fresh_adamw_layout(model)
    require_host_capacity(
        budget.maximum_file_byte_count, "PyTorch initial optimizer state", query_host_limit
    )
    records = read_pack(reference, budget, read)
    by_name = {record.name: record for record in records}
    if len(by_name) != len(specs) or any(
        (record := by_name.get(spec.canonical_name)) is None
        or record.dtype is not spec.element_dtype
        or record.shape != spec.shape.dimensions
        for spec in specs
    ):
        raise ValueError("initial optimizer inventory differs from the configured AdamW32 model")
    require_initial_storage_patterns(by_name, specs, ValueError)
