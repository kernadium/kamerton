"""Content-identity projections, the phase-stable source transaction and gradient snapshots."""

import hashlib

from kamerton_canonical.tensorpack import (
    tensorpack_inventory as read_tensor_pack_inventory,
)
from kamerton_python_shared.runner.record_projection import (
    PayloadInventoryReader,
    TransactionIdentityPolicy,
    content_identity,
)

from kamerton_jax.configuration import (
    ConfigurationRecord,
    plan_parameter_shapes,
    serialize_configuration,
)
from kamerton_jax.tensorpack import TensorPackResourceBudget

from ._artifact_budgets import artifact_budget
from ._ordinary_admission import ORDINARY_BUDGET as FORWARD_RESOURCE_BUDGET
from ._ordinary_admission import resolved_execution

__all__ = ["content_identity", "source_transaction_identity"]

_identity = TransactionIdentityPolicy[ConfigurationRecord, TensorPackResourceBudget](
    b"kamerton:python_jax:source-transaction:v1\x00",
    lambda configuration: hashlib.sha256(serialize_configuration(configuration)).hexdigest(),
    lambda configuration: plan_parameter_shapes(configuration.model_configuration),
    resolved_execution,
    read_tensor_pack_inventory,
    artifact_budget,
)

source_transaction_identity = _identity.source_transaction_identity
_inventory_sha256 = _identity.inventory_sha256
phase_snapshot_identity = _identity.phase_snapshot_identity
payload_inventory_reader = PayloadInventoryReader(
    read_tensor_pack_inventory, FORWARD_RESOURCE_BUDGET
)
