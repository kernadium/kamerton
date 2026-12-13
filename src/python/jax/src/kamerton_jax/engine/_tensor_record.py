"""Engine-private exact immutable tensor byte capture for graph and native-cache artifacts."""

import jax.numpy as jnp
import numpy as np

from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.kernels import KernelError, KernelErrorCode
from kamerton_jax.kernels.storage_port import tensor_storage_operations
from kamerton_jax.tensorpack import TensorDType, TensorRecord

_STORAGE_OPERATIONS = tensor_storage_operations()


def output_record(
    name: str, view: TensorView, shape: tuple[int, ...], dtype: ElementDataType
) -> TensorRecord:
    _STORAGE_OPERATIONS.reauthenticate_view(view)
    if (view.descriptor.shape_dimensions, view.descriptor.element_dtype) != (shape, dtype):
        raise RuntimeError("native graph output differs from its expected artifact record")
    host = np.asarray(_STORAGE_OPERATIONS.copy_to_host(view))
    if not bool(np.isfinite(host).all()):
        raise KernelError(KernelErrorCode.NONFINITE, "tensor artifact contains NaN or infinity")
    if dtype is ElementDataType.FP32:
        payload, code = host.astype("<f4", copy=False).tobytes(order="C"), TensorDType.FP32
    elif dtype is ElementDataType.BF16:
        if host.dtype != np.dtype(jnp.bfloat16):
            raise RuntimeError("native graph bf16 capture changed dtype")
        payload, code = (
            host.view(np.uint16).astype("<u2", copy=False).tobytes(order="C"),
            TensorDType.BF16,
        )
    else:
        raise RuntimeError("native graph output dtype is outside its declared numeric route")
    _STORAGE_OPERATIONS.reauthenticate_view(view)
    return TensorRecord(name=name, dtype=code, shape=shape, payload=payload)
