"""Given/When/Then refusals of forged reset authorities, checked against the oracle.

Every row forges exactly one authority value, names the exact Triton ResetMaterialErrorCode that
must fire when the provider is built, and requires the canonical test oracle to refuse the same
authority as well. The oracle is imported only by tests.
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, replace

import pytest
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_material import (
    OptimizerResetAuthority as OracleAuthority,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_material import (
    canonical_optimizer_reset_material_provider,
)

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    OptimizerVariant,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)
from kamerton_triton.runner.reset.optimizer_reset_material import (
    ResetMaterialError,
    ResetMaterialErrorCode,
    optimizer_reset_material_provider,
)
from tests.optimizer.reset.optimizer_reset_material_test_support import (
    FIXTURE_SEED,
    ORACLE_REFUSALS,
    ProviderFixture,
    authority,
    lineage_record,
    provider_fixture,
)
from tests.optimizer.state.optimizer_state_test_support import (
    OptimizerFixtureSettings,
    optimizer_configuration,
)


def _flip_last_byte(payload: bytes) -> bytes:
    return payload[:-1] + bytes((payload[-1] ^ 0x01,))


def _optimizer_free(fixture: ProviderFixture) -> AdmittedConfiguration:
    record = replace(
        validate_configuration(fixture.configuration),
        optimizer_configuration=None,
        workload_configuration=None,
    )
    payload = serialize_configuration(record)
    return parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def _without_optimizer(fixture: ProviderFixture) -> OracleAuthority:
    inference = _optimizer_free(fixture)
    return authority(
        inference, lineage_record(inference, FIXTURE_SEED, with_initial_optimizer_state=False)
    )


def _other_model_record(fixture: ProviderFixture) -> OracleAuthority:
    other = optimizer_configuration(
        OptimizerVariant.ADAMW32, OptimizerFixtureSettings(model_width=3)
    )
    lineage = authority(other, lineage_record(other, FIXTURE_SEED))
    return replace(
        fixture.authority,
        initialization_record_payload=lineage.initialization_record_payload,
        initialization_record_byte_count=lineage.initialization_record_byte_count,
        initialization_record_digest=lineage.initialization_record_digest,
    )


def _stateless_lineage(fixture: ProviderFixture) -> OracleAuthority:
    # The same model's optimizer-free lineage has an equal model_sha256 but no initial state.
    inference = _optimizer_free(fixture)
    lineage = authority(
        inference, lineage_record(inference, FIXTURE_SEED, with_initial_optimizer_state=False)
    )
    return replace(
        fixture.authority,
        initialization_record_payload=lineage.initialization_record_payload,
        initialization_record_byte_count=lineage.initialization_record_byte_count,
        initialization_record_digest=lineage.initialization_record_digest,
    )


def _text_configuration_payload(fixture: ProviderFixture) -> OracleAuthority:
    text = fixture.authority.configuration_payload.decode("ascii")
    return replace(
        fixture.authority,
        configuration_payload=text,  # type: ignore[arg-type]  # negative control: text payload
    )


@dataclass(frozen=True, slots=True)
class _FiveFieldAuthority:
    configuration_payload: bytes
    configuration_byte_count: int
    configuration_digest: str
    initialization_record_payload: bytes
    initialization_record_byte_count: int


type _AuthorityTamper = Callable[[ProviderFixture], object]


class WhenTheAuthorityIsTampered:
    @pytest.mark.parametrize(
        ("tamper", "expected_code"),
        [
            pytest.param(
                lambda fixture: replace(
                    fixture.authority,
                    configuration_payload=_flip_last_byte(fixture.authority.configuration_payload),
                ),
                ResetMaterialErrorCode.CONFIGURATION_AUTHENTICATION_FAILED,
                id="tampered_configuration_byte",
            ),
            pytest.param(
                lambda fixture: replace(
                    fixture.authority,
                    configuration_byte_count=fixture.authority.configuration_byte_count + 1,
                ),
                ResetMaterialErrorCode.CONFIGURATION_AUTHENTICATION_FAILED,
                id="configuration_byte_count_off_by_one",
            ),
            pytest.param(
                lambda fixture: replace(fixture.authority, configuration_digest="0" * 64),
                ResetMaterialErrorCode.CONFIGURATION_AUTHENTICATION_FAILED,
                id="configuration_digest_of_other_bytes",
            ),
            pytest.param(
                _without_optimizer,
                ResetMaterialErrorCode.OPTIMIZER_NOT_CONFIGURED,
                id="configuration_without_optimizer",
            ),
            pytest.param(
                lambda fixture: replace(
                    fixture.authority,
                    initialization_record_payload=_flip_last_byte(
                        fixture.authority.initialization_record_payload
                    ),
                ),
                ResetMaterialErrorCode.INITIALIZATION_RECORD_AUTHENTICATION_FAILED,
                id="tampered_initialization_record_byte",
            ),
            pytest.param(
                lambda fixture: replace(fixture.authority, initialization_record_digest="1" * 64),
                ResetMaterialErrorCode.INITIALIZATION_RECORD_AUTHENTICATION_FAILED,
                id="initialization_record_digest_of_other_bytes",
            ),
            pytest.param(
                _other_model_record,
                ResetMaterialErrorCode.INITIALIZATION_LINEAGE_MISMATCH,
                id="initialization_record_of_another_model",
            ),
            pytest.param(
                _stateless_lineage,
                ResetMaterialErrorCode.INITIALIZATION_LINEAGE_MISMATCH,
                id="initialization_record_without_optimizer_state",
            ),
            pytest.param(
                _text_configuration_payload,
                ResetMaterialErrorCode.INVALID_AUTHORITY,
                id="text_configuration_payload",
            ),
            pytest.param(
                lambda fixture: replace(fixture.authority, initialization_record_byte_count=True),
                ResetMaterialErrorCode.INVALID_AUTHORITY,
                id="boolean_record_byte_count",
            ),
            pytest.param(
                lambda fixture: _FiveFieldAuthority(
                    fixture.authority.configuration_payload,
                    fixture.authority.configuration_byte_count,
                    fixture.authority.configuration_digest,
                    fixture.authority.initialization_record_payload,
                    fixture.authority.initialization_record_byte_count,
                ),
                ResetMaterialErrorCode.INVALID_AUTHORITY,
                id="authority_missing_record_digest",
            ),
        ],
    )
    def should_refuse_construction_with_its_code_when_one_authority_value_is_forged(
        self, tamper: _AuthorityTamper, expected_code: ResetMaterialErrorCode
    ) -> None:
        # Given: an otherwise valid authority with exactly one forged value
        forged = tamper(provider_fixture())

        # When: python_triton and the oracle each try to build a provider from it
        with pytest.raises(ResetMaterialError) as captured:
            optimizer_reset_material_provider(
                authority=forged,  # type: ignore[arg-type]  # negative control: forged authority
            )
        with pytest.raises(ORACLE_REFUSALS) as oracle:
            canonical_optimizer_reset_material_provider(
                authority=forged,  # type: ignore[arg-type]  # negative control: forged authority
            )

        # Then: python_triton names the violated authority rule and the oracle also refuses
        assert captured.value.code is expected_code
        assert oracle.value is not None
