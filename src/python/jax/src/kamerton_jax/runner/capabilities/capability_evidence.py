"""Serialize the JAX compiler and storage observations bound to a native execution."""

import hashlib

from kamerton_python_shared.capability.compiler_emission import EmittedCapabilityFile
from kamerton_python_shared.capability.payloads import CapabilityPayloadCollector

from kamerton_jax.engine.capability.capability_assessment import ExecutedDTypeObservation


def executed_dtype_document(
    observation: ExecutedDTypeObservation, payloads: CapabilityPayloadCollector
) -> dict[str, object]:
    """Serialize one executed dtype record and detach its emitted files into sidecars."""
    if type(observation) is not ExecutedDTypeObservation:
        raise ValueError("capability serialization requires an exact executed dtype record")
    return {
        "dtype": observation.dtype.value,
        "result_dtype": observation.result_dtype.value,
        "output_words": list(observation.output_words),
        "compiler_text": observation.compiler_text,
        "compiler_text_sha256": hashlib.sha256(
            observation.compiler_text.encode("utf-8")
        ).hexdigest(),
        "compiler_options": [list(item) for item in observation.compiler_options],
        "emitted_files": [_file_document(file, payloads) for file in observation.emitted_files],
    }


def _file_document(
    file: EmittedCapabilityFile, payloads: CapabilityPayloadCollector
) -> dict[str, str]:
    return {
        "name": file.name,
        "path": payloads.retain(file.payload),
        "byte_count": str(len(file.payload)),
        "sha256": file.sha256,
    }
