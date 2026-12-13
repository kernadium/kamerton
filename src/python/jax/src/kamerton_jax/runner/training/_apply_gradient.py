"""JAX gradient authority: full incoming parameter/configuration/build joins before upload."""

from dataclasses import replace

from kamerton_python_shared.producer_records.gradient_joins import (
    GradientAuthorityAdapter,
    GradientAuthorityFields,
    GradientReportReader,
)
from kamerton_python_shared.runner.artifact_formats import TENSORPACK_FORMAT

from kamerton_jax import engine
from kamerton_jax.configuration import ConfigurationRecord, plan_parameter_shapes
from kamerton_jax.tensorpack import TensorDType, TensorRecord

from .._artifact_budgets import parameter_budget
from .._ordinary_admission import resolved_execution
from .._ordinary_errors import OrdinaryRequestError as ForwardRequestError
from .._ordinary_errors import invalid
from .._ordinary_graph import tensor_records
from .._producer_identity import ProducerFacts
from .._transaction_identity import phase_snapshot_identity, source_transaction_identity
from .._update_evidence import _reader

GradientAuthority = GradientAuthorityFields[engine.EngineStateArtifact, TensorRecord]

authenticate_gradients = GradientAuthorityAdapter[
    ConfigurationRecord, engine.EngineStateArtifact, ProducerFacts, TensorRecord, TensorDType
](
    GradientReportReader(_reader, TENSORPACK_FORMAT),
    lambda configuration, reference, payload: tensor_records(
        payload, reference.sha256, resource_budget=parameter_budget(configuration)
    ),
    lambda configuration: plan_parameter_shapes(configuration.model_configuration),
    (lambda record: record.dtype, TensorDType.FP32),
    (invalid, lambda message: ForwardRequestError("non_finite", 3, message)),
    phase_snapshot_identity,
    (
        source_transaction_identity,
        resolved_execution,
        lambda source, generation: replace(source, parameter_generation_id=generation),
    ),
)
_gradient_records = authenticate_gradients.records
