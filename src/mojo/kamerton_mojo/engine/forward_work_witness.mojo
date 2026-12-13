"""Owner-local native projection count derived from GRAPH-001 topology."""


def forward_projection_count(block_count: Int) -> UInt64:
    # derived: GRAPH-001 input/head plus up/gate/down in each block.
    return UInt64(2 + 3 * block_count)
