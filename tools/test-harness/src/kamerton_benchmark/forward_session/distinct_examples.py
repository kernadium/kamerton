"""A batch above 1 repeats one fixed set of distinct examples.

Row r of every batch above 1 holds example r mod 251, and the 251 examples are the first 251 rows
of the registered 2a input and target streams, so a batch of up to 251 rows is exactly the stream
prefix it was before. Every batch size of a network therefore reads the same examples: the
reference answers each one once, one example at a time, and every output row of every batch is
compared with its own example's answer. Batch 1 keeps its one stream row and its own answer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from kamerton_canonical.tensorpack import TensorRecord

# contract: the large batch repeats 251 distinct examples. A prime, so no
# power-of-two batch is a whole number of repeats and no row lines up with the same example in
# every repeat. A different count changes every large-batch input and its reference answers.
DISTINCT_EXAMPLE_COUNT = 251
# The workload descriptor member that names the examples file (absent at batch 1).
DESCRIPTOR_FIELD = "distinct_examples"
ROW_RULE = f"row r holds example r mod {DISTINCT_EXAMPLE_COUNT}"


def repeated_rows(record: TensorRecord, batch_size: int) -> TensorRecord:
    """A batch whose row r is the record's row r mod its row count, byte for byte."""
    rows = record.shape[0]
    stored = np.frombuffer(record.payload, dtype=np.uint8).reshape(rows, -1)
    order = np.arange(batch_size) % rows  # row r holds stored row r mod rows
    return type(record)(
        name=record.name,
        dtype=record.dtype,
        shape=(batch_size, *record.shape[1:]),
        payload=stored[order].tobytes(),
    )
