"""TensorPack-owned persisted-format refusal types."""


class TensorPackFormatError(ValueError):
    """Signal that authenticated bytes violate the frozen TensorPack v1 format."""


__all__ = ["TensorPackFormatError"]
