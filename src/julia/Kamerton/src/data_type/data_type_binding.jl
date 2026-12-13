const _SCALAR_CONVERSION_KAT_SOURCE_PATH = "spec/assets/conversion-kat/scalar-conversion-kat.v1.json"
const _FP64_TO_FP32_ROUTE_ID = :fp64_to_fp32_direct_rne_v1
const _FP64_TO_BF16_ROUTE_ID = :fp64_to_bf16_direct_rne_v1
const _ROUND_TO_NEAREST_TIES_TO_EVEN = :round_to_nearest_ties_to_even
const _FINITE_VALIDATION_RULE_REFERENCE = "NUMERICS-001:invariant-eight"
const _FP16_FINITE_VALIDATION_DEFERRED_REFERENCE = "NUMERICS-001:fp16_loss_scaling_and_overflow_skip"

abstract type DataTypeBinding end
abstract type _DataTypeBindingResult end

struct _ConversionBindingRequest
    source_dtype::TensorDType
    destination_dtype::TensorDType

    function _ConversionBindingRequest(
        source_dtype::TensorDType,
        destination_dtype::TensorDType,
    )
        return new(source_dtype, destination_dtype)
    end
end

struct _FiniteValidationBindingRequest
    dtype::TensorDType
    consumer_edge_id::String
    operation_id::String

    function _FiniteValidationBindingRequest(
        dtype::TensorDType,
        consumer_edge_id::AbstractString,
        operation_id::AbstractString,
    )
        edge = _require_data_type_identity(consumer_edge_id, "consumer edge identity")
        operation = _require_data_type_identity(operation_id, "operation identity")
        return new(dtype, edge, operation)
    end
end

struct _ScalarConversionAssetIdentity
    source_path::String
end

struct _ScalarConversionRouteIdentity
    route_id::Symbol
    source_dtype::TensorDType
    destination_dtype::TensorDType
    rounding::Symbol
end

"""Source asset and semantic route disclosure for an executed scalar conversion."""
struct ResolvedConversionRouteIdentity
    asset_identity::_ScalarConversionAssetIdentity
    route_identity::_ScalarConversionRouteIdentity
end

struct _DataTypeCapabilityRefusal
    reason_code::Symbol
    authority_reference::Union{Nothing,String}
end

struct _DataTypeBindingResolution{Value<:_DataTypeBindingResult}
    value::Union{Nothing,Value}
    refusal::Union{Nothing,_DataTypeCapabilityRefusal}

    function _DataTypeBindingResolution{Value}(
        value::Union{Nothing,Value},
        refusal::Union{Nothing,_DataTypeCapabilityRefusal},
    ) where {Value<:_DataTypeBindingResult}
        (value === nothing) != (refusal === nothing) || throw(
            DataTypeError(
                "a data-type binding resolution requires exactly one value or refusal",
            ),
        )
        return new{Value}(value, refusal)
    end
end

mutable struct _DataTypeBindingAdmissionToken end
const _DATA_TYPE_BINDING_ADMISSION_TOKEN = _DataTypeBindingAdmissionToken()

mutable struct _ConversionBinding{RouteId} <: DataTypeBinding
    function _ConversionBinding{RouteId}(
        admission_token::_DataTypeBindingAdmissionToken,
    ) where {RouteId}
        admission_token === _DATA_TYPE_BINDING_ADMISSION_TOKEN || throw(
            DataTypeError("conversion binding construction is internal and authenticated"),
        )
        RouteId in (_FP64_TO_FP32_ROUTE_ID, _FP64_TO_BF16_ROUTE_ID) ||
            throw(DataTypeError("conversion binding route is not admitted"))
        return new{RouteId}()
    end
end

mutable struct _FiniteValidationBinding{DType} <: DataTypeBinding
    function _FiniteValidationBinding{DType}(
        admission_token::_DataTypeBindingAdmissionToken,
    ) where {DType}
        admission_token === _DATA_TYPE_BINDING_ADMISSION_TOKEN || throw(
            DataTypeError(
                "finite-validation binding construction is internal and authenticated",
            ),
        )
        DType isa TensorDType ||
            throw(DataTypeError("finite-validation binding dtype is not admitted"))
        DType === FP16 && throw(
            DataTypeError(
                "fp16 finite validation is not admitted: NUMERICS-001 excludes fp16 loss scaling",
            ),
        )
        return new{DType}()
    end
end

const _AUTHENTICATED_DATA_TYPE_BINDINGS = WeakKeyDict{DataTypeBinding,Nothing}()
const _AUTHENTICATED_DATA_TYPE_BINDINGS_LOCK = ReentrantLock()

struct _ConversionBindingResult <: _DataTypeBindingResult
    exact_request_echo::_ConversionBindingRequest
    provider_identity::String
    resolved_route_identity::ResolvedConversionRouteIdentity
    binding::DataTypeBinding
end

struct _FiniteValidationBindingResult <: _DataTypeBindingResult
    exact_request_echo::_FiniteValidationBindingRequest
    provider_identity::String
    resolved_rule_reference::String
    binding::DataTypeBinding
end

function _require_data_type_identity(value, role::String)
    value isa AbstractString &&
    !isempty(value) &&
    all(character -> isprint(character) && !isspace(character), value) ||
        throw(DataTypeError("$role must be a nonempty printable token"))
    return String(value)
end

function _require_boolean(value, role::String)
    value isa Bool || throw(DataTypeError("$role must be boolean"))
    return value
end

function _supported_data_type_binding(value::Value) where {Value<:_DataTypeBindingResult}
    return _DataTypeBindingResolution{Value}(value, nothing)
end

function _refused_data_type_binding(
    ::Type{Value},
    reason_code::Symbol;
    authority_reference = nothing,
) where {Value<:_DataTypeBindingResult}
    reference =
        authority_reference === nothing ? nothing :
        _require_data_type_identity(authority_reference, "refusal authority reference")
    refusal = _DataTypeCapabilityRefusal(reason_code, reference)
    return _DataTypeBindingResolution{Value}(nothing, refusal)
end

function _register_data_type_binding(binding::DataTypeBinding)
    lock(_AUTHENTICATED_DATA_TYPE_BINDINGS_LOCK) do
        _AUTHENTICATED_DATA_TYPE_BINDINGS[binding] = nothing
    end
    return binding
end

function _require_registered_data_type_binding(binding::DataTypeBinding)
    authenticated = lock(_AUTHENTICATED_DATA_TYPE_BINDINGS_LOCK) do
        haskey(_AUTHENTICATED_DATA_TYPE_BINDINGS, binding)
    end
    authenticated ||
        throw(DataTypeError("data-type binding is missing, forged, or unauthenticated"))
    return nothing
end

function _conversion_requests_match(
    expected::_ConversionBindingRequest,
    actual::_ConversionBindingRequest,
)
    return expected.source_dtype === actual.source_dtype &&
           expected.destination_dtype === actual.destination_dtype
end

function _finite_validation_requests_match(
    expected::_FiniteValidationBindingRequest,
    actual::_FiniteValidationBindingRequest,
)
    return expected.dtype === actual.dtype &&
           expected.consumer_edge_id == actual.consumer_edge_id &&
           expected.operation_id == actual.operation_id
end

function _scalar_conversion_route_identity(destination_dtype::TensorDType)
    if destination_dtype === FP32
        return _ScalarConversionRouteIdentity(
            _FP64_TO_FP32_ROUTE_ID,
            FP64,
            FP32,
            _ROUND_TO_NEAREST_TIES_TO_EVEN,
        )
    elseif destination_dtype === BF16
        return _ScalarConversionRouteIdentity(
            _FP64_TO_BF16_ROUTE_ID,
            FP64,
            BF16,
            _ROUND_TO_NEAREST_TIES_TO_EVEN,
        )
    end
    throw(DataTypeError("conversion destination dtype has no admitted direct route"))
end

function _resolved_conversion_route_identity(destination_dtype::TensorDType)
    return ResolvedConversionRouteIdentity(
        _ScalarConversionAssetIdentity(_SCALAR_CONVERSION_KAT_SOURCE_PATH),
        _scalar_conversion_route_identity(destination_dtype),
    )
end

function _resolved_route_is_exact(
    expected::ResolvedConversionRouteIdentity,
    actual::ResolvedConversionRouteIdentity,
)
    return expected.asset_identity.source_path == actual.asset_identity.source_path &&
           expected.route_identity.route_id === actual.route_identity.route_id &&
           expected.route_identity.source_dtype === actual.route_identity.source_dtype &&
           expected.route_identity.destination_dtype ===
           actual.route_identity.destination_dtype &&
           expected.route_identity.rounding === actual.route_identity.rounding
end

function _conversion_tuple_is_supported(request::_ConversionBindingRequest)
    return request.source_dtype === FP64 && request.destination_dtype in (FP32, BF16)
end

function _authenticate_conversion_binding(binding)
    binding isa _ConversionBinding || throw(
        DataTypeError("conversion binding is missing, malformed, or the wrong variant"),
    )
    _require_registered_data_type_binding(binding)
    return _conversion_route_identity(binding)
end

function _conversion_route_identity(::_ConversionBinding{RouteId}) where {RouteId}
    return _resolved_conversion_route_identity(
        RouteId === _FP64_TO_FP32_ROUTE_ID ? FP32 : BF16,
    )
end

function _authenticate_finite_validation_binding(binding)
    binding isa _FiniteValidationBinding || throw(
        DataTypeError(
            "finite-validation binding is missing, malformed, or the wrong variant",
        ),
    )
    _require_registered_data_type_binding(binding)
    return _finite_validation_binding_dtype(binding)
end

_finite_validation_binding_dtype(::_FiniteValidationBinding{DType}) where {DType} = DType

function _convert_scalar_with_route(
    source::Float64,
    route_identity::ResolvedConversionRouteIdentity,
)
    _require_finite(source)
    source_bits = reinterpret(UInt64, source)
    result = if route_identity.route_identity.route_id === _FP64_TO_FP32_ROUTE_ID
        reinterpret(Float32, UInt32(_binary64_to_binary32_bits(source_bits)))
    else
        BFloat16(UInt16(_binary64_to_bfloat16_bits(source_bits)))
    end
    _require_finite(result)
    return result
end

function convert_scalar(source, binding)
    source isa Float64 ||
        throw(DataTypeError("conversion source must be an exact Float64 scalar"))
    route_identity = _authenticate_conversion_binding(binding)
    return _convert_scalar_with_route(source, route_identity)
end

convert_scalar(::Any) =
    throw(DataTypeError("conversion requires one authenticated conversion binding"))

_finite_scalar_dtype(::Float16) = FP16
_finite_scalar_dtype(::BFloat16) = BF16
_finite_scalar_dtype(::Float32) = FP32
_finite_scalar_dtype(::Float64) = FP64
_finite_scalar_dtype(::UInt8) = UINT8
_finite_scalar_dtype(::Int8) = INT8
_finite_scalar_dtype(::UInt32) = UINT32
_finite_scalar_dtype(::UInt64) = UINT64
_finite_scalar_dtype(::Any) = throw(
    DataTypeError(
        "finite validation requires a scalar or TensorView from the closed numeric dtype set",
    ),
)

function validate_finite(value, binding)
    binding_dtype = _authenticate_finite_validation_binding(binding)
    value_dtype = _finite_scalar_dtype(value)
    binding_dtype === value_dtype || throw(
        DataTypeError(
            "finite-validation value dtype does not match authenticated authority",
        ),
    )
    _require_finite(value)
    return nothing
end

validate_finite(::Any) = throw(
    DataTypeError("finite validation requires one authenticated finite-validation binding"),
)
