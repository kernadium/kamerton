"""Command line: python -m kamerton_quality.host_checks; exit 2 with the reason on a CPU that
cannot run the pinned OpenBLAS kernels, 0 on one that can."""

from __future__ import annotations

import sys

from kamerton_build.pinned_cpu import PINNED_CORE, core_refusal, host_cpu


def main() -> int:
    machine, flags = host_cpu()
    refusal = core_refusal(PINNED_CORE, machine, flags)
    if refusal is not None:
        print(f"pinned reference numerics cannot run here: {refusal}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
