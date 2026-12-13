"""Read only declared regular files beneath the request directory."""

import hashlib
import os
import stat
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference


def request_relative(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not path.parts
        or path.is_absolute()
        or path.as_posix() != value
        or ".." in path.parts
        or "\\" in value
        or "\0" in value
    ):
        raise ValueError("artifact path must be a canonical relative path")
    return path


def read_source(directory: Path, source: RequestArtifactReference, maximum: int) -> bytes:
    path = request_relative(source.path)
    count = int(source.byte_count)
    if not 0 < count <= maximum or str(count) != source.byte_count:
        raise ValueError(f"{source.name} exceeds its configured extent or has invalid byte count")
    directories = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as opened:
        parent = os.open(directory, directories)
        opened.callback(os.close, parent)
        for part in path.parts[:-1]:
            parent = os.open(part, directories, dir_fd=parent)
            opened.callback(os.close, parent)
        descriptor = os.open(path.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
        stream = opened.enter_context(os.fdopen(descriptor, "rb"))
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_size != count:
            raise OSError(f"{source.name} is not the declared regular file")
        payload = stream.read(count + 1)
    if len(payload) != count or hashlib.sha256(payload).hexdigest() != source.sha256:
        raise OSError(f"{source.name} does not match its declared contents")
    return payload
