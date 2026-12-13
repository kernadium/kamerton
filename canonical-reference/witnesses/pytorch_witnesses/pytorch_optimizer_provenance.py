"""Record the actual imported checkout, not rule-file or hand-maintained source digests."""

from pathlib import Path

import kamerton_canonical
from kamerton_canonical.runner.suite.generation_source import generation_source_record


def optimizer_source_identity() -> tuple[str, bool]:
    """Return the producing checkout's actual commit and dirty state."""
    source_root = Path(kamerton_canonical.__file__).resolve().parents[3]
    if source_root != Path(__file__).resolve().parents[3]:
        raise RuntimeError("optimizer witness and canonical imports must share one source root")
    record = generation_source_record(source_root)
    return record["source_commit"], record["source_dirty"]
