"""Valid non-fixed-point peer bytes distinguish preservation from re-encoding."""

from copy import replace

import numpy as np

from kamerton_canonical.optimizer.muon.codec import MuonMomentumEncoding
from kamerton_canonical.optimizer.muon.payload import MuonHybridPayload
from kamerton_canonical.optimizer.update.core import OptimizerStepResult


def with_nonfixed_second_neuron(result: OptimizerStepResult) -> OptimizerStepResult:
    """Install a valid historical q8 peer whose underflowed code must remain stored."""
    payload = result.optimizer_state.payload
    assert type(payload) is MuonHybridPayload
    momentum = dict(payload.muon_momentum)
    for name, encoding in momentum.items():
        assert type(encoding) is MuonMomentumEncoding
        down = encoding.parameter_role == "block_down_projection_weight"
        peer = (slice(None), 1) if down else (1, slice(None))
        codes, scales = encoding.moment_code.copy(), encoding.moment_scale.copy()
        codes[peer] = np.asarray([0, 126], dtype=np.uint8)
        scales[peer] = np.asarray(1, dtype=np.uint32).view(np.float32)
        momentum[name] = replace(encoding, moment_code=codes, moment_scale=scales)
    return replace(
        result,
        optimizer_state=replace(
            result.optimizer_state, payload=replace(payload, muon_momentum=momentum)
        ),
    )
