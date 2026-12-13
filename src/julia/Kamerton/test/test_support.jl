isdefined(@__MODULE__, :test_initialization_input) ||
    include("initialization/initialization_test_support.jl")
const TRAINING_CONFIGURATION_BYTE_COUNT = 834
const TRAINING_CONFIGURATION_SHA256 = "2a57f098542976304cef4febc2c941bb74475be48126605f6f49007622ea95e5"
const GRAPH_ONLY_CONFIGURATION_BYTE_COUNT = 562
const GRAPH_ONLY_CONFIGURATION_SHA256 = "760e4aa329c0ac1bbb89d3cdb5a3faa2b4a1490a7cb32ca4bfeff7ac153733f6"
const TENSORPACK_KNOWN_ANSWER_SHA256 = "24ab18829dbc0cdfb3f34ccf135909da6063de79dcffa454bc6428fddfaf6c01"
const TENSORPACK_KNOWN_ANSWER = hex2bytes(
    "6b616d6572746f6e5f74706b0000000001000000010000004000000000000000" *
    "010005010000000003000000000000000300000000000000de0758cb00000000" *
    "0300000000000000610000000000000000000000000000000000000000000000" *
    "0000000000000000000000000000000000000000000000000000000000000000" *
    "0001ff",
)
const EMPTY_TENSORPACK_KNOWN_ANSWER =
    hex2bytes("6b616d6572746f6e5f74706b0000000001000000000000004000000000000000")
const FP32_SCALAR_CONVERSION_KATS = (
    ("positive-zero", 0x0000000000000000, 0x00000000),
    ("negative-zero", 0x8000000000000000, 0x80000000),
    ("below-even-midpoint", 0x3ff000000fffffff, 0x3f800000),
    ("even-midpoint", 0x3ff0000010000000, 0x3f800000),
    ("above-even-midpoint", 0x3ff0000010000001, 0x3f800001),
    ("odd-lower-midpoint", 0x3ff0000030000000, 0x3f800002),
    ("negative-even-midpoint", 0xbff0000010000000, 0xbf800000),
    ("zero-subnormal-midpoint", 0x3690000000000000, 0x00000000),
    ("above-zero-subnormal-midpoint", 0x3690000000000001, 0x00000001),
    ("below-subnormal-normal-midpoint", 0x380fffffdfffffff, 0x007fffff),
    ("subnormal-normal-midpoint", 0x380fffffe0000000, 0x00800000),
    ("above-subnormal-normal-midpoint", 0x380fffffe0000001, 0x00800000),
    ("normal-carry", 0x3fffffffffffffff, 0x40000000),
    ("below-finite-overflow-midpoint", 0x47efffffefffffff, 0x7f7fffff),
)
const BF16_SCALAR_CONVERSION_KATS = (
    ("positive-zero", 0x0000000000000000, 0x0000),
    ("negative-zero", 0x8000000000000000, 0x8000),
    ("below-even-midpoint", 0x3ff00fffffffffff, 0x3f80),
    ("even-midpoint", 0x3ff0100000000000, 0x3f80),
    ("above-even-midpoint", 0x3ff0100000000001, 0x3f81),
    ("odd-lower-midpoint", 0x3ff0300000000000, 0x3f82),
    ("negative-even-midpoint", 0xbff0100000000000, 0xbf80),
    ("zero-subnormal-midpoint", 0x3790000000000000, 0x0000),
    ("above-zero-subnormal-midpoint", 0x3790000000000001, 0x0001),
    ("below-subnormal-normal-midpoint", 0x380fdfffffffffff, 0x007f),
    ("subnormal-normal-midpoint", 0x380fe00000000000, 0x0080),
    ("above-subnormal-normal-midpoint", 0x380fe00000000001, 0x0080),
    ("normal-carry", 0x3fffffffffffffff, 0x4000),
    ("negative-above-even-midpoint", 0x3ff0100008000000, 0x3f81),
    ("negative-below-odd-midpoint", 0x3ff02ffff8000000, 0x3f81),
    ("negative-above-zero-subnormal", 0x3790000800000000, 0x0001),
)
const DATA_TYPE_TEST_PROVIDER_IDENTITY = "julia.test.fixture"

"""Capture the actual typed refusal while keeping a successful call distinguishable."""
function captured_test_failure(operation)
    try
        operation()
        return nothing
    catch failure
        return failure
    end
end

"""Canonical fixture storage with explicit row-major provenance, never an implicit layout."""
function canonical_tensor_view(
    values::Vector{Element},
    dimensions::NTuple{Rank,UInt64},
) where {Element,Rank}
    strides = Kamerton._canonical_row_major_strides(dimensions)
    return TensorView(
        values;
        rank = Rank,
        shape_dimensions = dimensions,
        strides_elements = strides,
        storage_offset_elements = UInt64(0),
        storage_extent_elements = length(values),
        axis_order = Kamerton._expected_axis_order(strides),
        transform = NormalizedLayoutTransform(
            ntuple(axis -> UInt8(axis - 1), Rank),
            ntuple(_ -> UInt64(1), Rank),
        ),
        element_dtype = Kamerton._storage_element_dtype(Element),
    )
end

"""Rank-one fixture with explicit offset/stride provenance, shared by kernel tests."""
function rank_one_tensor_view(
    values::Vector{Element};
    stride::Int = 1,
    storage_offset::Int = 0,
) where {Element}
    storage = if stride == 1 && storage_offset == 0
        values
    else
        allocation = fill(first(values), storage_offset + (length(values) - 1) * stride + 1)
        for index in eachindex(values)
            allocation[storage_offset+(index-1)*stride+1] = values[index]
        end
        allocation
    end
    return TensorView(
        storage;
        rank = 1,
        shape_dimensions = (length(values),),
        strides_elements = (stride,),
        storage_offset_elements = storage_offset,
        storage_extent_elements = length(storage),
        axis_order = (0,),
        transform = NormalizedLayoutTransform((0,), (stride,)),
        element_dtype = Kamerton._storage_element_dtype(Element),
    )
end

function authenticated_conversion_binding(destination_dtype::TensorDType)
    request = Kamerton._ConversionBindingRequest(Kamerton.FP64, destination_dtype)
    resolution = Kamerton._resolve_conversion_binding(
        request;
        provider_identity = DATA_TYPE_TEST_PROVIDER_IDENTITY,
    )
    resolution.value === nothing &&
        throw(CapabilityRefused(String(resolution.refusal.reason_code)))
    return resolution.value.binding
end

function authenticated_finite_validation_binding(
    dtype::TensorDType;
    consumer_edge_id = "edge.fixture_to_finite_validation",
    operation_id = "fixture_operation",
)
    request =
        Kamerton._FiniteValidationBindingRequest(dtype, consumer_edge_id, operation_id)
    resolution = Kamerton._resolve_finite_validation_binding(
        request;
        provider_identity = DATA_TYPE_TEST_PROVIDER_IDENTITY,
    )
    resolution.value === nothing &&
        throw(CapabilityRefused(String(resolution.refusal.reason_code)))
    return resolution.value.binding
end

struct PoisonedBytes <: AbstractVector{UInt8}
    declared_length::Int
end

Base.size(payload::PoisonedBytes) = (payload.declared_length,)
Base.IndexStyle(::Type{PoisonedBytes}) = IndexLinear()
Base.getindex(::PoisonedBytes, ::Int) = error("poisoned bytes were traversed")

mutable struct PoisonedTensorStorageIdentity{Element} <:
               AbstractTensorStorageIdentity{Element}
    extent_elements::UInt64
    read_count::Int
    write_count::Int
end

PoisonedTensorStorageIdentity(::Type{Element}, extent_elements::UInt64) where {Element} =
    PoisonedTensorStorageIdentity{Element}(extent_elements, 0, 0)

Kamerton.storage_extent_elements(identity::PoisonedTensorStorageIdentity) =
    identity.extent_elements
Kamerton.storage_element_dtype(::PoisonedTensorStorageIdentity{Element}) where {Element} =
    Kamerton._storage_element_dtype(Element)

function Kamerton.read_storage_element(identity::PoisonedTensorStorageIdentity, ::Int)
    identity.read_count += 1
    error("poisoned tensor storage was read")
end

function Kamerton.write_storage_element!(
    identity::PoisonedTensorStorageIdentity{Element},
    ::Element,
    ::Int,
) where {Element}
    identity.write_count += 1
    error("poisoned tensor storage was written")
end

Base.isequal(left::PoisonedTensorStorageIdentity, right::PoisonedTensorStorageIdentity) =
    left === right
Base.hash(identity::PoisonedTensorStorageIdentity, seed::UInt) =
    hash(objectid(identity), seed)

function poisoned_tensor_view(
    ::Type{Element};
    shape_dimensions::NTuple{Rank,UInt64},
    strides_elements::NTuple{Rank,UInt64},
    storage_offset_elements::UInt64 = UInt64(0),
    storage_extent_elements::UInt64,
    axis_order::NTuple{Rank,UInt8},
) where {Element,Rank}
    identity = PoisonedTensorStorageIdentity(Element, storage_extent_elements)
    view = TensorView(
        identity;
        rank = Rank,
        shape_dimensions = shape_dimensions,
        strides_elements = strides_elements,
        storage_offset_elements = storage_offset_elements,
        storage_extent_elements = storage_extent_elements,
        axis_order = axis_order,
        transform = NormalizedLayoutTransform(
            ntuple(axis -> UInt8(axis - 1), Rank),
            ntuple(_ -> UInt64(1), Rank),
        ),
        element_dtype = Kamerton._storage_element_dtype(Element),
    )
    return view, identity
end

function poisoned_process_address_view(::Type{Element}, case_id::String) where {Element}
    process_maximum = UInt64(typemax(Int))
    if case_id == "offset-typemax-int"
        return poisoned_tensor_view(
            Element;
            shape_dimensions = (UInt64(1), UInt64(1)),
            strides_elements = (UInt64(1), UInt64(1)),
            storage_offset_elements = process_maximum,
            storage_extent_elements = process_maximum + UInt64(1),
            axis_order = (UInt8(0), UInt8(1)),
        )
    elseif case_id == "offset-typemax-int-plus-one"
        return poisoned_tensor_view(
            Element;
            shape_dimensions = (UInt64(1), UInt64(1)),
            strides_elements = (UInt64(1), UInt64(1)),
            storage_offset_elements = process_maximum + UInt64(1),
            storage_extent_elements = process_maximum + UInt64(2),
            axis_order = (UInt8(0), UInt8(1)),
        )
    elseif case_id == "stride-reaches-typemax-int"
        return poisoned_tensor_view(
            Element;
            shape_dimensions = (UInt64(2), UInt64(1)),
            strides_elements = (process_maximum, UInt64(1)),
            storage_extent_elements = process_maximum + UInt64(1),
            axis_order = (UInt8(0), UInt8(1)),
        )
    end
    error("unknown poisoned process-address case: $case_id")
end

function poisoned_contiguous_view(
    ::Type{Element},
    shape_dimensions::NTuple{Rank,UInt64};
    storage_offset_elements::UInt64 = UInt64(0),
) where {Element,Rank}
    strides = ntuple(Rank) do axis
        axis == Rank ? UInt64(1) : prod(shape_dimensions[(axis+1):Rank])
    end
    extent = Rank == 0 ? UInt64(1) : prod(shape_dimensions)
    return poisoned_tensor_view(
        Element;
        shape_dimensions,
        strides_elements = strides,
        storage_offset_elements,
        storage_extent_elements = storage_offset_elements + extent,
        axis_order = ntuple(axis -> UInt8(axis - 1), Rank),
    )
end

mutable struct BoundaryReadableTensorStorageIdentity{Element} <:
               AbstractTensorStorageIdentity{Element}
    extent_elements::UInt64
    value::Element
    read_indices::Vector{Int}
    write_count::Int
end

Kamerton.storage_extent_elements(identity::BoundaryReadableTensorStorageIdentity) =
    identity.extent_elements
Kamerton.storage_element_dtype(
    ::BoundaryReadableTensorStorageIdentity{Element},
) where {Element} = Kamerton._storage_element_dtype(Element)

function Kamerton.read_storage_element(
    identity::BoundaryReadableTensorStorageIdentity{Element},
    index::Int,
) where {Element}
    push!(identity.read_indices, index)
    return identity.value
end

function Kamerton.write_storage_element!(
    identity::BoundaryReadableTensorStorageIdentity{Element},
    ::Element,
    ::Int,
) where {Element}
    identity.write_count += 1
    error("boundary-readable tensor storage was written")
end

Base.isequal(
    left::BoundaryReadableTensorStorageIdentity,
    right::BoundaryReadableTensorStorageIdentity,
) = left === right
Base.hash(identity::BoundaryReadableTensorStorageIdentity, seed::UInt) =
    hash(objectid(identity), seed)

function boundary_readable_tensor_view(value::Element) where {Element}
    process_maximum = UInt64(typemax(Int))
    identity = BoundaryReadableTensorStorageIdentity(process_maximum, value, Int[], 0)
    view = TensorView(
        identity;
        rank = 1,
        shape_dimensions = (UInt64(1),),
        strides_elements = (UInt64(1),),
        storage_offset_elements = process_maximum - UInt64(1),
        storage_extent_elements = process_maximum,
        axis_order = (UInt8(0),),
        transform = NormalizedLayoutTransform((0,), (1,)),
        element_dtype = Kamerton._storage_element_dtype(Element),
    )
    return view, identity
end

function tensorpack_budget(;
    maximum_file_byte_count = 1 << 20,
    maximum_tensor_count = 64,
    maximum_total_payload_byte_count = 1 << 18,
)
    return TensorPackResourceBudget(
        maximum_file_byte_count = maximum_file_byte_count,
        maximum_tensor_count = maximum_tensor_count,
        maximum_total_payload_byte_count = maximum_total_payload_byte_count,
    )
end

function authenticated_tensorpack(payload; resource_budget = tensorpack_budget())
    return read_tensor_pack(
        payload;
        expected_sha256 = hash_tensor_pack(payload),
        resource_budget = resource_budget,
    )
end

function canonical_configuration_record(; include_optimizer::Bool)
    optimizer_configuration =
        include_optimizer ?
        OptimizerConfiguration(
            variant_payload = OptimizerVariantPayload(),
            optimizer_variant = "adamw32",
            learning_rate = 0.01,
            beta_one = 0.9,
            beta_two = 0.999,
            optimizer_epsilon = 1.0e-8,
            weight_decay = 0.1,
        ) : nothing
    return ConfigurationRecord(
        workload_configuration = include_optimizer ?
                                 WorkloadConfiguration(
            batch_size = 4,
            loss_identity = :softmax_cross_entropy,
        ) : nothing,
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = ModelConfiguration(
            input_width = 8,
            model_width = 8,
            intermediate_width = 11,
            block_count = 2,
            output_width = 7,
            output_bias = false,
            rms_epsilon = 2.0^-20,
        ),
        optimizer_configuration = optimizer_configuration,
        execution_configuration = ExecutionConfiguration(
            engine_id = "none",
            backend_id = "none",
            provider_id = "none",
            configuration_id = "case1a_bf16",
            target_id = "none",
            device_id = "none",
            master_dtype = "fp32",
            compute_dtype = "bf16",
            accumulation_dtype = "fp64",
            storage_dtype = "bf16",
            materialization_permission = "none",
        ),
    )
end

"""Describe an OpenBLAS CPU fixture without claiming any execution occurred."""
function cpu_blas_test_execution(configuration_id; compute_dtype = :bf16)
    return ExecutionConfiguration(
        engine_id = "julia",
        backend_id = "cpu_blas",
        provider_id = "julia_project_owned_blas",
        configuration_id = configuration_id,
        target_id = "native",
        device_id = "cpu",
        master_dtype = :fp32,
        compute_dtype = compute_dtype,
        accumulation_dtype = :fp32,
        storage_dtype = compute_dtype,
        materialization_permission = "none",
    )
end

function authenticated_configuration_fixture(bytes)
    return validate_configuration(
        parse_configuration(
            bytes;
            expected_byte_count = length(bytes),
            expected_sha256 = configuration_sha256(bytes),
        ),
    )
end

function configuration_identity_replace(
    record;
    model = record.model_configuration,
    workload = record.workload_configuration,
    optimizer = record.optimizer_configuration,
    execution = record.execution_configuration,
)
    return ConfigurationRecord(
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        workload_configuration = workload,
        optimizer_configuration = optimizer,
        execution_configuration = execution,
    )
end

function configuration_identity_optimizer(source; changes...)
    fields = (;
        (name => getfield(source, name) for name in fieldnames(OptimizerConfiguration))...
    )
    return OptimizerConfiguration(; merge(fields, (; changes...))...)
end

function golden_tensorpack_sources(golden, roles)
    return Tuple(
        RunnerArtifactPayload(
            RunnerOutputDeclaration(
                name,
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                "$name.tensorpack",
            ),
            golden[role],
        ) for (name, role) in roles
    )
end

"""Capture the actual child command without changing its environment or exit status."""
function captured_test_process(command)
    stdout_capture, stderr_capture = IOBuffer(), IOBuffer()
    process = run(
        pipeline(ignorestatus(command); stdout = stdout_capture, stderr = stderr_capture),
    )
    return (;
        exit_code = process.exitcode,
        stdout = take!(stdout_capture),
        stderr = take!(stderr_capture),
    )
end

function assert_extent_refusal(
    failure,
    identities...;
    code = :extent_overflow,
    escaped_result = nothing,
)
    @test failure isa OperatorError
    @test failure.code === code
    @test !(failure isa InexactError)
    for identity in identities
        @test identity.read_count == 0
        @test identity.write_count == 0
    end
    escaped_result === nothing || @test escaped_result[] === nothing
    return nothing
end
