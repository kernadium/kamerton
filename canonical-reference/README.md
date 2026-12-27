# kamerton

The readable reference of the Kamerton project, in Python and NumPy.

Kamerton runs one neural network recipe in several independent engines and compares them.
This package defines the expected calculation: BF16 rounding, random numbers, the layers,
their gradients and the optimizers. It is written to be read and checked, not to be fast.

## Install

```sh
pip install kamerton
```

The import module is named `kamerton_canonical`.

It needs Python 3.14 and exactly NumPy 2.5.5, mpmath 1.3.0 and rfc8785 0.1.4. The project's
stored answers were made with these versions.

## Example

```python
from kamerton_canonical.data_type import bfloat16_bits_from_float64, float64_from_bfloat16_bits
from kamerton_canonical.random_number_generation import philox4x32_10, uniform_fraction

words = philox4x32_10(counter=(0, 0, 0, 0), key=(0, 0))
print([f"{word:08x}" for word in words])  # ['6627e8d5', 'e169c58d', 'bc57ac4c', '9b00dbd8']
print(uniform_fraction(words[0]))  # 0.3990464210510254

bits = bfloat16_bits_from_float64(0.1)
print(hex(bits), float64_from_bfloat16_bits(bits))  # 0x3dcd 0.10009765625
```

## Not in this package

The engines, the benchmarks, the stored answers and the program that makes them are in the
repository. This is a preview, and interfaces may change.

## License

Apache License 2.0. The package also contains tables from bitsandbytes under the MIT License;
see NOTICE.
