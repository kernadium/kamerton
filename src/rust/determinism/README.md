# kamerton-determinism

Reproducible random numbers and normal samples in Rust, without dependencies and without
`unsafe` code.

Every number has an address: a seed, a stream and a position. The same address gives the same
bits, in any order and on any thread. The Rust engines of the Kamerton project use this crate to
make their starting weights.

## Example

```rust
use kamerton_determinism::{
    RandomInputError, StrictNormalMath, indexed_normal, philox4x32_10, uniform_fraction,
};

fn main() -> Result<(), RandomInputError> {
    // The ten-round Philox permutation, with its published test vector.
    let words = philox4x32_10([0; 4], [0; 2]);
    assert_eq!(words, [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]);
    println!("{}", uniform_fraction(words[0]));

    // One normal sample, addressed by key, matrix and element.
    let mut math = StrictNormalMath::admit()?;
    let first = indexed_normal(7, 0, 0, &mut math)?;
    let again = indexed_normal(7, 0, 0, &mut math)?;
    assert_eq!(first.to_bits(), again.to_bits());
    Ok(())
}
```

`StrictNormalMath::admit` first checks that this machine calculates a set of known values
correctly, and refuses otherwise.

The feature `test-support` belongs to the project's own tests and can change at any time.
Tested with Rust 1.99.1 and 1.100.1. This is a preview, and interfaces may change.

## License

Apache License 2.0. The logarithm is a port of CORE-MATH under the MIT License; see NOTICE.
