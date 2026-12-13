"""Explicit synthetic Python producer meanings; never actual source/runtime evidence."""

from kamerton_canonical.runner.protocol.consumed_versions import (
    ConsumedVersions,
    current_consumed_versions,
)

_SPEC_KEYS = frozenset(
    {
        "graph",
        "initialization",
        "optimizer_age",
        "parameter_roles",
        "neuron_reset_prng",
        "update_cohorts",
    }
)
_FORMAT_KEYS = frozenset(
    {
        "activation_cache",
        "case_manifest",
        "configuration",
        "gradient_snapshot",
        "initialization_record",
        "optimizer_fp32",
        "optimizer_q8",
        "optimizer_state",
        "neuron_reset_event",
        "neuron_reset_generation_ledger",
        "tensorpack",
    }
)


def synthetic_producer_versions() -> ConsumedVersions:
    """Use the one value owner with an explicit fixture consumption roster, not all keys."""
    source = current_consumed_versions()
    return ConsumedVersions(
        spec_versions=tuple(pair for pair in source.spec_versions if pair[0] in _SPEC_KEYS),
        file_format_versions=tuple(
            pair for pair in source.file_format_versions if pair[0] in _FORMAT_KEYS
        ),
        protocol_versions=tuple(pair for pair in source.protocol_versions if pair[0] == "engine"),
    )
