"""Exact ARCH-001 operation-name bindings for reusable host-side Triton facades."""

from kamerton_canonical.runner.protocol.request_records import parse_request as shared_parse_request
from kamerton_python_shared.runner import request_transport as runner_request_transport

from kamerton_triton import (
    configuration,
    data_type,
    diagnostics,
    optimizer,
    random_number_generation,
    runner,
    tensorpack,
)
from kamerton_triton.runner import __main__ as process_entry


class WhenHostSideFacadeOperationsAreInspected:
    def should_bind_exact_names_when_existing_family_leaves_are_exposed(self) -> None:
        # Given: host-side facades with complete shared leaves or snapshot-only diagnostics
        expected = {
            configuration: ("parse_configuration", "validate_configuration"),
            random_number_generation: ("generate_words", "uniform_fraction"),
            data_type: ("convert_scalar",),
            tensorpack: ("read_tensor_pack", "write_tensor_pack"),
            diagnostics: ("inspect", "propose_reset_plan", "validate_completed_reset"),
            optimizer: ("apply_step", "create_state", "dump_state", "load_state"),
        }

        # When: their explicit public exports are inspected
        observed = {facade: tuple(facade.__all__) for facade in expected}

        # Then: exact operation names use the shared leaves without extra operation aliases
        assert all(name in observed[facade] for facade, names in expected.items() for name in names)
        assert vars(process_entry)["run_ordinary_command"] is (
            runner_request_transport.run_ordinary_command
        )
        assert vars(runner_request_transport)["parse_request"] is shared_parse_request
        assert "uniform_conversion" not in observed[random_number_generation]
        assert "binary64_to_binary32_bits" not in observed[data_type]
        assert "binary64_to_bfloat16_bits" not in observed[data_type]
        assert "decode" not in observed[tensorpack]
        assert "write" not in observed[tensorpack]

    def should_omit_deferred_operations_when_the_admitted_facades_are_inspected(self) -> None:
        # Given: cancellation is deferred; the Triton reset composes from its own module, unbound
        deferred = {runner: ("cancel",), optimizer: ("reset_state",)}

        # When: the admitted ordinary facades are inspected
        exposed = {
            facade: tuple(name for name in names if name in facade.__all__ or hasattr(facade, name))
            for facade, names in deferred.items()
        }

        # Then: neither operation is bound until its own ownership decision admits it
        assert exposed == {runner: (), optimizer: ()}
