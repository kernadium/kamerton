"""Optimizer concern: state, transactions, cohorts, codecs, and neuron reset.

The facade is deliberately inert so importing a contract leaf such as ``state_artifact`` never
executes the update implementation; import names from their owning modules, such as ``core``.
"""

__all__: list[str] = []
