"""Content-identity projections, the phase-stable source transaction and gradient snapshots."""

from kamerton_python_shared.runner.record_projection import (
    PayloadInventoryReader,
    TransactionIdentityPolicy,
    content_identity,
)

from kamerton_triton.configuration import AdmittedConfiguration, plan_parameter_shapes
from kamerton_triton.tensorpack import ResourceBudget, read_tensor_pack_inventory

from ._artifact_budgets import artifact_budget
from ._ordinary_admission import resolved_execution
from ._ordinary_artifacts import FORWARD_RESOURCE_BUDGET

__all__ = ["content_identity", "source_transaction_identity"]

_identity = TransactionIdentityPolicy[AdmittedConfiguration, ResourceBudget](
    b"kamerton:python_triton:source-transaction:v1\x00",
    lambda configuration: configuration.configuration_sha256,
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
