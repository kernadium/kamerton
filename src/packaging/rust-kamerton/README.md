# kamerton

Kamerton implements the same neural network recipe in several independent engines, so their
correctness and execution costs can be compared on the same work.

This crate gives the published Rust parts under one name. Today that is one part:
`kamerton::determinism`, reproducible random numbers and normal samples
(crate `kamerton-determinism`).

The engines are built from the repository. This is a preview, and interfaces may change.
