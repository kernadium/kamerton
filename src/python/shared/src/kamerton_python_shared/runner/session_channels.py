"""Keep the binary control pipe separate from Python and native-library diagnostics."""

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import BinaryIO


@contextmanager
def capture_session_channels() -> Iterator[tuple[BinaryIO, BinaryIO]]:
    """Duplicate control descriptors before moving stdout to stderr and hiding stdin.

    Redirection happens before engine preparation imports or opens its runtime. Both ordinary
    Python writes and native writes to descriptor 1 therefore reach the diagnostic pipe.
    """
    sys.stdout.flush()
    saved_input = os.dup(0)
    saved_output = os.dup(1)
    try:
        with (
            os.fdopen(os.dup(saved_input), "rb", buffering=0) as incoming,
            os.fdopen(os.dup(saved_output), "wb", buffering=0) as outgoing,
            Path(os.devnull).open("rb") as hidden_input,
            redirect_stdout(sys.stderr),
        ):
            try:
                os.dup2(hidden_input.fileno(), 0)
                os.dup2(2, 1)
                yield incoming, outgoing
            finally:
                try:
                    sys.stdout.flush()
                finally:
                    try:
                        os.dup2(saved_input, 0)
                    finally:
                        os.dup2(saved_output, 1)
    finally:
        os.close(saved_input)
        os.close(saved_output)
