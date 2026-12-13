"""The closed NAMESPACE-001 model projection, using config's canonical codec."""

from std.collections import List

from kamerton_mojo.configuration.errors import ConfigurationError
from kamerton_mojo.configuration.records import (
    ModelConfiguration,
)
from kamerton_mojo.configuration.serialization import (
    _append_integer_field,
    _append_number_field,
    _append_text,
)
from kamerton_mojo.cryptography.sha256 import _sha256_hex


def _model_identity(
    model: ModelConfiguration,
) raises ConfigurationError -> String:
    var value = ModelConfiguration(
        Int64(model.input_width()),
        Int64(model.model_width()),
        Int64(model.intermediate_width()),
        Int64(model.block_count()),
        Int64(model.output_width()),
        model.output_bias(),
        model.rms_epsilon(),
    )
    var output = List[UInt8]()
    _append_text(output, "{")
    _append_integer_field(output, "block_count", value.block_count())
    _append_text(output, ",")
    _append_integer_field(output, "input_width", value.input_width())
    _append_text(output, ",")
    _append_integer_field(
        output, "intermediate_width", value.intermediate_width()
    )
    _append_text(
        output, ',"model_graph_semantics_id":"residual_swiglu_mlp_v1",'
    )
    _append_integer_field(output, "model_width", value.model_width())
    _append_text(
        output,
        ',"output_bias":true,' if value.output_bias() else ',"output_bias":false,',
    )
    _append_integer_field(output, "output_width", value.output_width())
    _append_text(output, ',"projection_name":"model_sha256",')
    _append_number_field(output, "rms_epsilon", value.rms_epsilon())
    _append_text(output, "}")
    try:
        return _sha256_hex(output)
    except _:
        raise ConfigurationError.authentication
