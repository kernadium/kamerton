"""Given/When/Then host-boundary controls for the engine-state dump operation."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from kamerton_triton.engine import (
    EngineStateDumpError,
    EngineStateDumpErrorCode,
    ParameterRegistry,
    dump_state,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    admitted_configuration,
)


class WhenEngineStateDumpAuthenticatesItsInputs:
    def should_refuse_a_stale_configuration_before_registry_or_destination_access(
        self,
        tmp_path: Path,
    ) -> None:
        # Given: a stale configuration, foreign registry, and absent destination
        configuration = admitted_configuration()
        object.__setattr__(configuration, "configuration_sha256", "0" * 64)
        destination = tmp_path / "must-not-exist.tpk"

        # When: engine.dump_state reauthenticates its configuration first
        with pytest.raises(EngineStateDumpError) as captured:
            dump_state(configuration, cast(ParameterRegistry, object()), destination)

        # Then: no registry observation or destination publication occurs
        assert captured.value.code is EngineStateDumpErrorCode.INVALID_CONFIGURATION
        assert not destination.exists()

    def should_refuse_a_foreign_registry_before_destination_access(self, tmp_path: Path) -> None:
        # Given: an authentic configuration, foreign registry, and absent destination
        destination = tmp_path / "must-not-exist.tpk"

        # When: engine.dump_state authenticates the complete parameter inventory
        with pytest.raises(EngineStateDumpError) as captured:
            dump_state(
                admitted_configuration(),
                cast(ParameterRegistry, object()),
                destination,
            )

        # Then: the exact typed refusal leaves the destination absent
        assert captured.value.code is EngineStateDumpErrorCode.INVALID_PARAMETER_REGISTRY
        assert not destination.exists()
