"""Device-generic resident optimizer buffer owner and backend ops contract."""

from std.collections import List

from kamerton_mojo.engine.device_backend import (
    ComputeBackend,
    DeviceBufferSlot,
    ModelExecutionFailure,
    STATUS_NON_FINITE,
)
from kamerton_mojo.engine.model_backward_result import ModelGradientBuffer
from kamerton_mojo.engine.model_parameters import ModelParameters
from kamerton_mojo.optimizer.resident.resident_reset_ports import (
    _ResidentNumericalResetRequest,
)
from kamerton_mojo.optimizer.resident.resident_state_ports import (
    _ResidentNumericalUpdateRequest,
)

comptime STATUS_UPDATE_COUNT_OVERFLOW = Int32(2)
comptime STATUS_INVALID_Q8_STATE = Int32(3)
comptime STATUS_INVALID_FP32_STATE = Int32(4)
comptime Q8_BLOCK_SIZE = 256


def q8_scale_count(element_count: Int) -> Int:
    return (element_count + Q8_BLOCK_SIZE - 1) // Q8_BLOCK_SIZE


def _raise_common_optimizer_status(
    code: Int32, invalid_fp32_reason: String
) raises ModelExecutionFailure:
    if code == 0:
        return
    if code == STATUS_UPDATE_COUNT_OVERFLOW:
        raise ModelExecutionFailure.execution("optimizer:update_count_overflow")
    if code == STATUS_INVALID_Q8_STATE:
        raise ModelExecutionFailure.execution("optimizer:invalid_q8_state")
    if code == STATUS_INVALID_FP32_STATE:
        raise ModelExecutionFailure.execution(invalid_fp32_reason)
    if code == STATUS_NON_FINITE:
        raise ModelExecutionFailure.non_finite()
    raise ModelExecutionFailure.execution("optimizer:execution_status_refused")


def raise_optimizer_update_status_failure(
    code: Int32,
) raises ModelExecutionFailure:
    """Translate one closed optimizer update status word into a typed failure."""
    _raise_common_optimizer_status(code, "optimizer:invalid_optimizer_state")


def raise_optimizer_reset_status_failure(
    code: Int32,
) raises ModelExecutionFailure:
    """Translate one closed reset status word into a typed failure."""
    _raise_common_optimizer_status(code, "optimizer:invalid_reset_state")


def find_gradient_buffer_index[
    Backend: ComputeBackend
](
    gradients: List[ModelGradientBuffer[Backend]], canonical_name: String
) raises -> Int:
    for idx in range(len(gradients)):
        if gradients[idx].canonical_name == canonical_name:
            return idx
    raise Error("optimizer:gradient_inventory_mismatch")


struct ModelParameterOptimizerBuffers[
    F32: DeviceBufferSlot, U8: DeviceBufferSlot
](Movable):
    """One canonical parameter's resident FP32 or blockwise-Q8 moment buffers."""

    var canonical_name: String
    var fp32_first: List[Self.F32]
    var fp32_second: List[Self.F32]
    var q8_first_codes: List[Self.U8]
    var q8_first_scales: List[Self.F32]
    var q8_second_codes: List[Self.U8]
    var q8_second_scales: List[Self.F32]

    def __init__(
        out self,
        canonical_name: String,
        var first_moment: Self.F32,
        var second_moment: Self.F32,
    ):
        self.canonical_name = canonical_name
        self.fp32_first = List[Self.F32](capacity=1)
        self.fp32_first.append(first_moment^)
        self.fp32_second = List[Self.F32](capacity=1)
        self.fp32_second.append(second_moment^)
        self.q8_first_codes = List[Self.U8]()
        self.q8_first_scales = List[Self.F32]()
        self.q8_second_codes = List[Self.U8]()
        self.q8_second_scales = List[Self.F32]()

    def __init__(
        out self,
        canonical_name: String,
        var first_codes: Self.U8,
        var first_scales: Self.F32,
        var second_codes: Self.U8,
        var second_scales: Self.F32,
    ):
        self.canonical_name = canonical_name
        self.fp32_first = List[Self.F32]()
        self.fp32_second = List[Self.F32]()
        self.q8_first_codes = List[Self.U8](capacity=1)
        self.q8_first_codes.append(first_codes^)
        self.q8_first_scales = List[Self.F32](capacity=1)
        self.q8_first_scales.append(first_scales^)
        self.q8_second_codes = List[Self.U8](capacity=1)
        self.q8_second_codes.append(second_codes^)
        self.q8_second_scales = List[Self.F32](capacity=1)
        self.q8_second_scales.append(second_scales^)

    def uses_blockwise_q8(self) -> Bool:
        return len(self.q8_first_codes) == 1

    def validate_fp32_inventory(self, element_count: Int) raises:
        if (
            len(self.fp32_first) != 1
            or len(self.fp32_second) != 1
            or len(self.q8_first_codes) != 0
            or len(self.q8_first_scales) != 0
            or len(self.q8_second_codes) != 0
            or len(self.q8_second_scales) != 0
            or self.fp32_first[0].length() != element_count
            or self.fp32_second[0].length() != element_count
        ):
            raise Error("optimizer:state_inventory_mismatch")

    def validate_q8_inventory(
        self,
        element_count: Int,
        signed_codebook: List[Self.U8],
        unsigned_codebook: List[Self.U8],
    ) raises:
        var scales = q8_scale_count(element_count)
        var slots_ok = (
            len(self.fp32_first) == 0
            and len(self.fp32_second) == 0
            and len(self.q8_first_codes) == 1
            and len(self.q8_first_scales) == 1
            and len(self.q8_second_codes) == 1
            and len(self.q8_second_scales) == 1
        )
        if not slots_ok:
            raise Error("optimizer:state_inventory_mismatch")
        var extents_ok = (
            self.q8_first_codes[0].length() == element_count
            and self.q8_second_codes[0].length() == element_count
            and self.q8_first_scales[0].length() == scales
            and self.q8_second_scales[0].length() == scales
        )
        var codebooks_ok = (
            len(signed_codebook) == 1
            and len(unsigned_codebook) == 1
            and signed_codebook[0].length() == 1024
            and unsigned_codebook[0].length() == 1024
        )
        if not extents_ok or not codebooks_ok:
            raise Error("optimizer:state_inventory_mismatch")


struct ModelOptimizerBuffers[
    F32: DeviceBufferSlot, U8: DeviceBufferSlot, U64: DeviceBufferSlot
](Movable):
    """Single resident optimizer buffer owner across CPU RAM and MAX GPU VRAM."""

    var parameter_states: List[
        ModelParameterOptimizerBuffers[Self.F32, Self.U8]
    ]
    var first_beta_products: Self.F32
    var second_beta_products: Self.F32
    var update_count: Self.U64
    var signed_codebook: List[Self.U8]
    var unsigned_codebook: List[Self.U8]
    var gradient_template: Self.U8
    var gradient_payload_offsets: List[Int]
    var gradient_crc_offsets: List[Int]

    def __init__(
        out self,
        var parameter_states: List[
            ModelParameterOptimizerBuffers[Self.F32, Self.U8]
        ],
        var first_beta_products: Self.F32,
        var second_beta_products: Self.F32,
        var update_count: Self.U64,
        var signed_codebook: List[Self.U8],
        var unsigned_codebook: List[Self.U8],
        var gradient_template: Self.U8,
        var gradient_payload_offsets: List[Int],
        var gradient_crc_offsets: List[Int],
    ):
        self.parameter_states = parameter_states^
        self.first_beta_products = first_beta_products^
        self.second_beta_products = second_beta_products^
        self.update_count = update_count^
        self.signed_codebook = signed_codebook^
        self.unsigned_codebook = unsigned_codebook^
        self.gradient_template = gradient_template^
        self.gradient_payload_offsets = gradient_payload_offsets^
        self.gradient_crc_offsets = gradient_crc_offsets^


struct ModelOptimizerStepOutput[
    F32: DeviceBufferSlot, U8: DeviceBufferSlot, U64: DeviceBufferSlot
](Movable):
    """Fresh candidate master parameters, moments, beta products, and count."""

    var next_masters: Optional[ModelParameters[Self.F32]]
    var next_states: Optional[
        List[ModelParameterOptimizerBuffers[Self.F32, Self.U8]]
    ]
    var next_first_products: Optional[Self.F32]
    var next_second_products: Optional[Self.F32]
    var next_update_count: Optional[Self.U64]

    def __init__(
        out self,
        var next_masters: ModelParameters[Self.F32],
        var next_states: List[
            ModelParameterOptimizerBuffers[Self.F32, Self.U8]
        ],
        var next_first_products: Self.F32,
        var next_second_products: Self.F32,
        var next_update_count: Self.U64,
    ):
        self.next_masters = Optional(next_masters^)
        self.next_states = Optional(next_states^)
        self.next_first_products = Optional(next_first_products^)
        self.next_second_products = Optional(next_second_products^)
        self.next_update_count = Optional(next_update_count^)


struct ModelResetStepOutput[F32: DeviceBufferSlot, U8: DeviceBufferSlot](
    Movable
):
    """Fresh candidate master parameters, reset moments, and fingerprint."""

    var next_masters: Optional[ModelParameters[Self.F32]]
    var next_states: Optional[
        List[ModelParameterOptimizerBuffers[Self.F32, Self.U8]]
    ]
    var next_first_products: Optional[Self.F32]
    var next_second_products: Optional[Self.F32]
    var next_fingerprint_sha256: String

    def __init__(
        out self,
        var next_masters: ModelParameters[Self.F32],
        var next_states: List[
            ModelParameterOptimizerBuffers[Self.F32, Self.U8]
        ],
        var next_first_products: Self.F32,
        var next_second_products: Self.F32,
        next_fingerprint_sha256: String,
    ):
        self.next_masters = Optional(next_masters^)
        self.next_states = Optional(next_states^)
        self.next_first_products = Optional(next_first_products^)
        self.next_second_products = Optional(next_second_products^)
        self.next_fingerprint_sha256 = next_fingerprint_sha256


trait ModelOptimizerOps(Deinitable, Movable):
    """Backend-specific optimizer, reset, and digest execution over ComputeBackend."""

    comptime Backend: ComputeBackend
    comptime U8: DeviceBufferSlot
    comptime U64: DeviceBufferSlot

    def upload_u8(
        mut self, mut backend: Self.Backend, values: List[UInt8]
    ) raises -> Self.U8:
        ...

    def upload_u64(
        mut self, mut backend: Self.Backend, values: List[UInt64]
    ) raises -> Self.U64:
        ...

    def upload_f32_words(
        mut self, mut backend: Self.Backend, words: List[UInt32]
    ) raises -> Self.Backend.F32:
        ...

    def download_u8(
        mut self, mut backend: Self.Backend, mut buf: Self.U8
    ) raises -> List[UInt8]:
        ...

    def download_u64(
        mut self, mut backend: Self.Backend, mut buf: Self.U64
    ) raises -> List[UInt64]:
        ...

    def download_f32_words(
        mut self, mut backend: Self.Backend, mut buf: Self.Backend.F32
    ) raises -> List[UInt32]:
        ...

    def compute_parameter_fingerprint(
        mut self,
        mut backend: Self.Backend,
        mut masters: ModelParameters[Self.Backend.F32],
        mut template: Self.U8,
        offsets: List[Int],
    ) raises -> String:
        ...

    def compute_gradient_digest(
        mut self,
        mut backend: Self.Backend,
        mut gradients: List[ModelGradientBuffer[Self.Backend]],
        mut buffers: ModelOptimizerBuffers[Self.Backend.F32, Self.U8, Self.U64],
    ) raises -> String:
        ...

    def apply_update(
        mut self,
        mut backend: Self.Backend,
        mut masters: ModelParameters[Self.Backend.F32],
        mut gradients: List[ModelGradientBuffer[Self.Backend]],
        mut current: ModelOptimizerBuffers[Self.Backend.F32, Self.U8, Self.U64],
        request: _ResidentNumericalUpdateRequest,
        mut status: Self.Backend.I32,
    ) raises ModelExecutionFailure -> ModelOptimizerStepOutput[
        Self.Backend.F32, Self.U8, Self.U64
    ]:
        ...

    def apply_reset(
        mut self,
        mut backend: Self.Backend,
        mut masters: ModelParameters[Self.Backend.F32],
        mut current: ModelOptimizerBuffers[Self.Backend.F32, Self.U8, Self.U64],
        mut fingerprint_template: Self.U8,
        fingerprint_offsets: List[Int],
        request: _ResidentNumericalResetRequest,
        mut status: Self.Backend.I32,
    ) raises ModelExecutionFailure -> ModelResetStepOutput[
        Self.Backend.F32, Self.U8
    ]:
        ...
