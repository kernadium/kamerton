"""Triton gradient authority: full incoming parameter/configuration/build joins before upload."""

from dataclasses import replace

from kamerton_python_shared.producer_records.gradient_joins import (
    GradientAuthorityAdapter,
    GradientAuthorityFields,
    GradientReportReader,
)
from kamerton_python_shared.runner.artifact_formats import TENSORPACK_FORMAT

from kamerton_triton import engine
from kamerton_triton.configuration import AdmittedConfiguration, plan_parameter_shapes
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.tensorpack import TensorRecord, read_tensor_pack

from .._artifact_budgets import parameter_budget
from .._ordinary_admission import resolved_execution
from .._ordinary_errors import ForwardRequestError, invalid
from .._producer_identity import ProducerFacts
from .._transaction_identity import phase_snapshot_identity, source_transaction_identity
from .._update_evidence import _reader

GradientAuthority = GradientAuthorityFields[engine.EngineStateArtifact, TensorRecord]

authenticate_gradients = GradientAuthorityAdapter[
    AdmittedConfiguration, engine.EngineStateArtifact, ProducerFacts, TensorRecord, ElementDataType
](
    GradientReportReader(_reader, TENSORPACK_FORMAT),
    lambda configuration, reference, payload: (
        read_tensor_pack(payload, reference.sha256, parameter_budget(configuration)).records
    ),
    lambda configuration: plan_parameter_shapes(configuration.model_configuration),
    (lambda record: record.element_data_type, ElementDataType.FP32),
    (invalid, lambda message: ForwardRequestError("non_finite", 3, message)),
    phase_snapshot_identity,
    (
        source_transaction_identity,
        resolved_execution,
        lambda source, generation: replace(source, parameter_generation_id=generation),
    ),
)
_gradient_records = authenticate_gradients.records
