"""Adopt persisted update generations through authenticated report outputs, never ambient paths."""

from dataclasses import replace

from kamerton_python_shared.producer_records.state_joins import (
    ParameterAuthorityAdapter,
    ResetProducerFormats,
    StateProducerReader,
)
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_CONTRACT

from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.engine import EngineStateArtifact

from ._ordinary_artifacts import read_artifact as read_authenticated_artifact
from ._ordinary_state_roles import RESET_INPUT_FORMATS, RESET_OUTPUT_FORMATS
from ._reset_history import authenticate_reset_event
from ._update_evidence import _reader

parameter_authority = ParameterAuthorityAdapter[ConfigurationRecord, EngineStateArtifact](
    StateProducerReader(_reader),
    ResetProducerFormats(RESET_INPUT_FORMATS, RESET_OUTPUT_FORMATS, PROTOCOL_CONTRACT),
    read_authenticated_artifact,
    authenticate_reset_event,
    lambda parameters, generation: replace(parameters, parameter_generation_id=generation),
)
