"""Fixed q8 tie/zero/partial-block operands retained for the physical codec regression."""

import numpy as np
from numpy.typing import NDArray


def normalized_codebook_inputs(book: NDArray[np.float32]) -> NDArray[np.float32]:
    """Keep endpoints, exact/adjacent midpoint discriminators and a partial scale-one block."""

    midpoints = (book[:-1].astype(np.float64) + book[1:].astype(np.float64)) * 0.5
    rounded = midpoints.astype(np.float32)
    if not np.any(rounded.astype(np.float64) == midpoints):
        raise AssertionError("codebook fixture contains no exactly representable midpoint")
    candidates = np.concatenate(
        (
            book,
            rounded,
            np.nextafter(rounded, np.float32(-np.inf)),
            np.nextafter(rounded, np.float32(np.inf)),
            np.asarray((0.0, -0.0), dtype=np.float32),
        )
    )
    blocks = [
        np.concatenate((np.ones(1, dtype=np.float32), candidates[start : start + 255]))
        for start in range(0, candidates.size, 255)
    ]
    return np.concatenate(blocks)


def partial_block_gradients() -> NDArray[np.float32]:
    """Return the same 4097-value scale-one discriminators under the current exact table."""

    values = np.zeros(4097, dtype=np.float32)
    values[:2] = np.asarray((0x3F020000, 0x3EB22B20), dtype=np.uint32).view(np.float32)
    values[2] = np.float32(1.0)
    values[8:17] = np.asarray(
        (1.0, 1e-9, -1e-9, 2.0**-30, 2.75e-7, 2.0**-149, 0.0, -0.0, 1e-4),
        dtype=np.float32,
    )
    values[-1] = np.float32(-0.25)
    return values
