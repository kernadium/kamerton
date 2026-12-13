"""python_iree default small-fixture TensorPack budget; ordinary runner scales via record_budget."""

from kamerton_canonical.tensorpack import TensorPackResourceBudget

MAXIMUM_FILE_BYTE_COUNT = 64 * 1024 * 1024
GRAPH_RESOURCE_BUDGET = TensorPackResourceBudget(
    maximum_file_byte_count=MAXIMUM_FILE_BYTE_COUNT,
    # contract: the Python family's ordinary record ceiling
    # (kamerton_python_shared.data_type.artifact_budgets.ORDINARY_MAXIMUM_TENSOR_COUNT); another
    # value would admit or refuse record counts unlike every other ordinary artifact.
    maximum_tensor_count=65_536,
    maximum_total_payload_byte_count=MAXIMUM_FILE_BYTE_COUNT,
)
