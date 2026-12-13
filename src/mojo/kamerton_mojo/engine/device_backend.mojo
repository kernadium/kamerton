"""Device-generic storage buffer and compute backend traits for CPU and MAX GPU."""

from kamerton_mojo.configuration import ModelConfiguration


comptime STATUS_OK = Int32(0)
comptime STATUS_NON_FINITE = Int32(1)
comptime STATUS_CLASS_INDEX_OUT_OF_RANGE = Int32(2)


@fieldwise_init
struct ModelExecutionFailure(ImplicitlyCopyable, Writable):
    """Typed execution failure shared across CPU and MAX GPU model engines."""

    var _kind: UInt8
    var _message: String

    @staticmethod
    def execution(message: String) -> Self:
        return Self(UInt8(1), message)

    @staticmethod
    def usage(message: String) -> Self:
        return Self(UInt8(2), message)

    @staticmethod
    def non_finite(message: String = "model_execution:non_finite") -> Self:
        return Self(UInt8(3), message)

    @staticmethod
    def from_status(code: Int32) -> Self:
        if code == STATUS_CLASS_INDEX_OUT_OF_RANGE:
            return Self.usage("class_index_out_of_range")
        return Self.non_finite()

    def exit_code(self) -> Int32:
        if self._kind == 2:
            return 2
        if self._kind == 3:
            return 3
        return 1

    def message(self) -> String:
        return self._message

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self._message)


@fieldwise_init
struct BatchWidth(ImplicitlyCopyable):
    """Row-major 2D extent `(batch, width)` for rowwise and featurewise ops."""

    var batch: Int
    var width: Int

    def count(self) -> Int:
        return self.batch * self.width


@fieldwise_init
struct ProjectionShape(ImplicitlyCopyable):
    """Dimensions of one linear projection `Y[batch, out] = X[batch, in] @ W.T`."""

    var batch: Int
    var input_width: Int
    var output_width: Int


@fieldwise_init
struct ModelForwardGeometry(ImplicitlyCopyable):
    """Checked scalar dimensions for one forward or reverse execution pass."""

    var batch_size: Int
    var input_width: Int
    var model_width: Int
    var intermediate_width: Int
    var output_width: Int
    var rms_epsilon: Float32

    @staticmethod
    def from_model(model: ModelConfiguration, batch_size: Int) -> Self:
        return Self(
            batch_size,
            Int(model.input_width()),
            Int(model.model_width()),
            Int(model.intermediate_width()),
            Int(model.output_width()),
            Float32(model.rms_epsilon()),
        )

    def input_count(self) -> Int:
        return self.batch_size * self.input_width

    def residual_count(self) -> Int:
        return self.batch_size * self.model_width

    def intermediate_count(self) -> Int:
        return self.batch_size * self.intermediate_width

    def output_count(self) -> Int:
        return self.batch_size * self.output_width

    def residual_dims(self) -> BatchWidth:
        return BatchWidth(self.batch_size, self.model_width)

    def output_dims(self) -> BatchWidth:
        return BatchWidth(self.batch_size, self.output_width)

    def input_proj_shape(self) -> ProjectionShape:
        return ProjectionShape(
            self.batch_size, self.input_width, self.model_width
        )

    def up_proj_shape(self) -> ProjectionShape:
        return ProjectionShape(
            self.batch_size, self.model_width, self.intermediate_width
        )

    def down_proj_shape(self) -> ProjectionShape:
        return ProjectionShape(
            self.batch_size, self.intermediate_width, self.model_width
        )

    def output_proj_shape(self) -> ProjectionShape:
        return ProjectionShape(
            self.batch_size, self.model_width, self.output_width
        )


trait DeviceBufferSlot(Deinitable, Movable):
    """Typed contiguous buffer residing in host RAM or device memory."""

    def length(self) -> Int:
        ...


trait ComputeBackend(Deinitable, Movable):
    """Backend storage and primitive-launch contract shared by CPU and MAX GPU."""

    comptime compute_dtype: DType
    comptime F32: DeviceBufferSlot
    comptime Compute: DeviceBufferSlot
    comptime I32: DeviceBufferSlot
    comptime U32: DeviceBufferSlot

    def alloc_f32(self, count: Int) raises -> Self.F32:
        ...

    def alloc_compute(self, count: Int) raises -> Self.Compute:
        ...

    def alloc_i32(self, count: Int) raises -> Self.I32:
        ...

    def alloc_u32(self, count: Int) raises -> Self.U32:
        ...

    def upload_f32(self, values: List[Float32]) raises -> Self.F32:
        ...

    def upload_u32(self, values: List[UInt32]) raises -> Self.U32:
        ...

    def upload_f32_into(
        mut self, values: List[Float32], mut dst: Self.F32
    ) raises:
        ...

    def upload_compute_bytes(
        self, payload: List[UInt8], count: Int
    ) raises -> Self.Compute:
        ...

    def upload_f32_bytes(
        self, payload: List[UInt8], count: Int
    ) raises -> Self.F32:
        ...

    def download_compute_bytes(
        self, mut buf: Self.Compute
    ) raises -> List[UInt8]:
        ...

    def download_f32_bytes(self, mut buf: Self.F32) raises -> List[UInt8]:
        ...

    def download_f32_bits(mut self, mut buf: Self.F32) raises -> List[UInt64]:
        ...

    def download_compute_bits(
        mut self, mut buf: Self.Compute
    ) raises -> List[UInt64]:
        ...

    def reset_status(mut self, mut status: Self.I32) raises:
        ...

    def prepare_compute_from_f32(
        mut self, mut src: Self.F32, mut dst: Self.Compute, mut status: Self.I32
    ) raises:
        ...

    def project(
        mut self,
        mut input: Self.Compute,
        mut weight: Self.Compute,
        mut output: Self.Compute,
        shape: ProjectionShape,
        mut status: Self.I32,
    ) raises:
        ...

    def project_biased(
        mut self,
        mut input: Self.Compute,
        mut weight: Self.Compute,
        mut bias: Self.Compute,
        mut output: Self.Compute,
        shape: ProjectionShape,
        mut status: Self.I32,
    ) raises:
        ...

    def rms_norm_forward(
        mut self,
        mut residual: Self.Compute,
        mut scale: Self.Compute,
        mut normalized: Self.Compute,
        mut mean_sq: Self.F32,
        mut inv_rms: Self.F32,
        dims: BatchWidth,
        eps: Float32,
        mut status: Self.I32,
    ) raises:
        ...

    def swiglu_forward(
        mut self,
        mut up: Self.Compute,
        mut gate: Self.Compute,
        mut gated: Self.Compute,
        count: Int,
        mut status: Self.I32,
    ) raises:
        ...

    def residual_forward(
        mut self,
        mut residual: Self.Compute,
        mut delta: Self.Compute,
        mut next_residual: Self.Compute,
        count: Int,
        mut status: Self.I32,
    ) raises:
        ...

    def mse_loss_forward(
        mut self,
        mut prediction: Self.Compute,
        mut target: Self.Compute,
        mut loss: Self.F32,
        count: Int,
        mut status: Self.I32,
    ) raises:
        ...

    def cross_entropy_loss_forward(
        mut self,
        mut logits: Self.Compute,
        mut classes: Self.U32,
        mut softmax_prob: Self.F32,
        mut loss: Self.F32,
        dims: BatchWidth,
        mut status: Self.I32,
    ) raises:
        ...

    def mse_loss_backward(
        mut self,
        mut prediction: Self.Compute,
        mut target: Self.Compute,
        mut pred_grad: Self.Compute,
        count: Int,
        mut status: Self.I32,
    ) raises:
        ...

    def cross_entropy_loss_backward(
        mut self,
        mut softmax_prob: Self.F32,
        mut classes: Self.U32,
        mut logits_grad: Self.Compute,
        dims: BatchWidth,
        mut status: Self.I32,
    ) raises:
        ...

    def project_backward(
        mut self,
        mut input: Self.Compute,
        mut weight: Self.Compute,
        mut out_grad: Self.Compute,
        mut input_grad: Self.Compute,
        mut weight_grad: Self.F32,
        shape: ProjectionShape,
        mut status: Self.I32,
    ) raises:
        ...

    def output_bias_backward(
        mut self,
        mut out_grad: Self.Compute,
        mut bias_grad: Self.F32,
        dims: BatchWidth,
        mut status: Self.I32,
    ) raises:
        ...

    def rms_norm_backward(
        mut self,
        mut residual: Self.Compute,
        mut scale: Self.Compute,
        mut out_grad: Self.Compute,
        mut inv_rms: Self.F32,
        mut input_grad: Self.Compute,
        mut scale_grad: Self.F32,
        dims: BatchWidth,
        mut status: Self.I32,
    ) raises:
        ...

    def swiglu_backward(
        mut self,
        mut up: Self.Compute,
        mut gate: Self.Compute,
        mut out_grad: Self.Compute,
        mut up_grad: Self.Compute,
        mut gate_grad: Self.Compute,
        count: Int,
        mut status: Self.I32,
    ) raises:
        ...

    def residual_backward(
        mut self,
        mut out_grad: Self.Compute,
        mut bypass_grad: Self.Compute,
        mut down_grad: Self.Compute,
        count: Int,
        mut status: Self.I32,
    ) raises:
        ...

    def add_gradients(
        mut self,
        mut left: Self.Compute,
        mut right: Self.Compute,
        mut result: Self.Compute,
        count: Int,
        mut status: Self.I32,
    ) raises:
        ...

    def download_compute_bits_and_status(
        mut self, mut output: Self.Compute, mut status: Self.I32
    ) raises -> Tuple[List[UInt64], Int32]:
        ...

    def read_status(mut self, mut status: Self.I32) raises -> Int32:
        ...

    def completed_projection_count(self) -> UInt64:
        ...

    def storage_dtype_identifier(self) -> String:
        ...
