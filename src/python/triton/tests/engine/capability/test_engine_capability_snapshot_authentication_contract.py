"""Given/When/Then contracts for authenticating a composed engine capability snapshot.

A capability snapshot binds dtype rows, provider predicates, topology slots and instruction
routes to one canonical evidence artifact and one executed device. Each test composes a real
snapshot from synthetic physical observations (the canonical capability test support) and then
replaces exactly one member, asserting the exact refusal the snapshot or its member raises.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import pytest

from kamerton_triton.data_type import ElementDataType
from kamerton_triton.engine.capability.capabilities import (
    EngineCapabilitySnapshot,
    InstructionMechanismKind,
    InstructionRoute,
    NativeMatrixTileShape,
    dtype_predicate_id,
)
from kamerton_triton.engine.capability.capability_identity import CapabilitySnapshotError
from kamerton_triton.engine.capability.capability_topology import (
    CapabilityFactSlot,
    CapabilityFactState,
)
from tests.runner.capabilities.proven_capability_test_support import proven_capability_snapshot

_FORGED: Any = ("forged",)


def _snapshot() -> EngineCapabilitySnapshot:
    return proven_capability_snapshot()


def _with_first_route(
    snapshot: EngineCapabilitySnapshot, route: InstructionRoute
) -> tuple[InstructionRoute, ...]:
    return (route, *snapshot.instruction_routes[1:])


def _other_device_query_rows(snapshot: EngineCapabilitySnapshot) -> object:
    other_device = replace(snapshot.device_identity, device_id="hip_gpu1")
    first = snapshot.dtype_capabilities[0]
    original_query = first.type_present_query
    assert original_query is not None
    query = replace(original_query, executed_device_identity=other_device)
    rows = (replace(first, type_present_query=query), *snapshot.dtype_capabilities[1:])
    return replace(snapshot, dtype_capabilities=rows)


def _other_tile_reason(snapshot: EngineCapabilitySnapshot) -> object:
    first = snapshot.instruction_routes[0]
    predicate = first.native_matrix_tile_shapes.route_predicate
    assert predicate is not None
    tiles: CapabilityFactSlot[tuple[NativeMatrixTileShape, ...]] = (
        CapabilityFactSlot.not_applicable("other_reason", predicate)
    )
    route = replace(first, native_matrix_tile_shapes=tiles)
    return replace(snapshot, instruction_routes=_with_first_route(snapshot, route))


def _reported_tiles(
    snapshot: EngineCapabilitySnapshot,
) -> CapabilityFactSlot[tuple[NativeMatrixTileShape, ...]]:
    return CapabilityFactSlot.reported(
        (NativeMatrixTileShape("16", "16", "16"),), snapshot.instruction_routes[0].runtime_query
    )


class WhenASnapshotOrOneOfItsRowsIsRebuilt:
    @pytest.mark.parametrize(
        ("mutate", "message"),
        (
            pytest.param(
                lambda snapshot: replace(snapshot, device_identity=_FORGED),
                "snapshot device identity must be exact",
                id="forged-device",
            ),
            pytest.param(
                lambda snapshot: replace(
                    snapshot, dtype_capabilities=snapshot.dtype_capabilities[::-1]
                ),
                "dtype capabilities must preserve the denominator",
                id="reordered-dtypes",
            ),
            pytest.param(
                lambda snapshot: replace(snapshot, provider_predicates=_FORGED),
                "provider predicates must be exact",
                id="forged-predicates",
            ),
            pytest.param(
                lambda snapshot: replace(snapshot, topology=_FORGED),
                "topology must be exact",
                id="forged-topology",
            ),
            pytest.param(
                lambda snapshot: replace(snapshot, evidence_artifact=_FORGED),
                "capability evidence artifact must be exact",
                id="forged-artifact",
            ),
            pytest.param(
                lambda snapshot: replace(
                    snapshot,
                    device_identity=replace(snapshot.device_identity, device_id="hip_gpu1"),
                ),
                "artifact device key differs from the snapshot",
                id="other-device-key",
            ),
            pytest.param(
                _other_device_query_rows,
                "snapshot query binds a different executed device",
                id="query-from-other-device",
            ),
            pytest.param(
                lambda snapshot: replace(
                    snapshot, instruction_routes=snapshot.instruction_routes[::-1]
                ),
                "instruction routes are not in canonical order",
                id="reordered-routes",
            ),
            pytest.param(
                lambda snapshot: replace(
                    snapshot,
                    instruction_routes=(
                        snapshot.instruction_routes[0],
                        *snapshot.instruction_routes,
                    ),
                ),
                "instruction route key is duplicated",
                id="duplicated-route",
            ),
            pytest.param(
                lambda snapshot: replace(
                    snapshot,
                    instruction_routes=_with_first_route(
                        snapshot, replace(snapshot.instruction_routes[0], claimed=False)
                    ),
                ),
                "review candidate admits only claimed vector_alu rows",
                id="unclaimed-route",
            ),
            pytest.param(
                _other_tile_reason,
                "vector tile shapes need the exact false matrix route",
                id="other-tile-reason",
            ),
            pytest.param(
                lambda snapshot: replace(
                    snapshot.dtype_capabilities[0], dtype=ElementDataType.UINT8
                ),
                "dtype capability is outside the denominator",
                id="dtype-row-uint8",
            ),
            pytest.param(
                lambda snapshot: replace(
                    snapshot.dtype_capabilities[0], library_accelerated=cast(Any, 0)
                ),
                "library_accelerated capability answer is invalid",
                id="dtype-row-integer-claim",
            ),
            pytest.param(
                lambda snapshot: replace(
                    snapshot.dtype_capabilities[0], native_matrix_core_query=_FORGED
                ),
                "native_matrix_core_on_this_device boolean needs exact evidence, no missing proof",
                id="dtype-row-forged-query",
            ),
            pytest.param(
                lambda snapshot: replace(
                    snapshot.provider_predicates,
                    software_managed_shared_memory_route_present=_FORGED,
                ),
                "shared-memory route predicate must be boolean",
                id="provider-forged-claim",
            ),
            pytest.param(
                lambda snapshot: replace(
                    snapshot.provider_predicates, target_identity_observed_query=_FORGED
                ),
                "target identity query must be exact",
                id="provider-forged-query",
            ),
            pytest.param(
                lambda snapshot: replace(
                    snapshot.instruction_routes[0], dtype=ElementDataType.UINT8
                ),
                "instruction route dtype is outside the denominator",
                id="route-uint8",
            ),
            pytest.param(
                lambda snapshot: replace(snapshot.instruction_routes[0], mechanism_kind="vector"),
                "instruction mechanism kind must be exact",
                id="route-text-kind",
            ),
            pytest.param(
                lambda snapshot: replace(snapshot.instruction_routes[0], claimed=cast(Any, 1)),
                "instruction route claim must be boolean",
                id="route-integer-claim",
            ),
            pytest.param(
                lambda snapshot: replace(
                    snapshot.instruction_routes[0], native_matrix_tile_shapes=_FORGED
                ),
                "instruction tile shapes must be one fact slot",
                id="route-forged-tiles",
            ),
            pytest.param(
                lambda snapshot: replace(snapshot.instruction_routes[0], runtime_query=_FORGED),
                "instruction route query must be exact",
                id="route-forged-query",
            ),
            pytest.param(
                lambda snapshot: replace(
                    snapshot.instruction_routes[0],
                    mechanism_kind=InstructionMechanismKind.MATRIX,
                ),
                "claimed matrix route needs reported tile shapes",
                id="matrix-route-without-tiles",
            ),
            pytest.param(
                lambda snapshot: replace(
                    snapshot.instruction_routes[0],
                    claimed=False,
                    native_matrix_tile_shapes=_reported_tiles(snapshot),
                ),
                "non-matrix instruction route cannot report tile shapes",
                id="unclaimed-route-with-tiles",
            ),
            pytest.param(
                lambda _snapshot: NativeMatrixTileShape("16", "16", "0"),
                "native matrix tile k must be canonical positive-u64 text",
                id="tile-zero-inner",
            ),
            pytest.param(
                lambda _snapshot: dtype_predicate_id(ElementDataType.UINT8, "type_present"),
                "predicate dtype is outside the capability denominator",
                id="predicate-uint8",
            ),
        ),
    )
    def should_refuse_a_snapshot_that_no_longer_authenticates(
        self, mutate: Callable[[EngineCapabilitySnapshot], object], message: str
    ) -> None:
        # Given: one authentic composed snapshot
        snapshot = _snapshot()

        # When: exactly one member or row field is replaced and the value is rebuilt
        with pytest.raises(CapabilitySnapshotError) as refused:
            mutate(snapshot)

        # Then: the replaced member or field is refused with its exact reason
        assert str(refused.value) == message

    def should_admit_a_claimed_matrix_route_with_reported_tiles(self) -> None:
        # Given: an authentic vector route and a reported native matrix tile shape
        snapshot = _snapshot()

        # When: the route is rebuilt as a claimed matrix route with that tile shape
        route = replace(
            snapshot.instruction_routes[0],
            mechanism_kind=InstructionMechanismKind.MATRIX,
            native_matrix_tile_shapes=_reported_tiles(snapshot),
        )

        # Then: the matrix route carries exactly the reported tile shape
        assert (route.native_matrix_tile_shapes.state, route.native_matrix_tile_shapes.value) == (
            CapabilityFactState.REPORTED,
            (NativeMatrixTileShape("16", "16", "16"),),
        )
