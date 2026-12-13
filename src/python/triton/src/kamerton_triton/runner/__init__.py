"""python_triton runner-owned composition, verbs and process entry.

The package init is deliberately inert, like the canonical reference's package root: it imports
nothing and exports nothing, and every caller imports the owning runner submodule explicitly.
Importing one runner-owned module, such as the data-type binding composition root
``.data_type_binding``, therefore runs only that module's own dependencies, and every dependency
is a visible import that the isolation tests observe.

Cancellation stays deferred. ``reset-neurons`` composes the python_triton-owned neuron reset in
``.reset.optimizer_reset``; every registered verb this unit does not implement publishes
PROTOCOL-001 ``operation_not_implemented``.
"""

__all__: list[str] = []
