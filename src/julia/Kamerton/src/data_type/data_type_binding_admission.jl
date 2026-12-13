function _admit_conversion_binding_result(
    expected_request,
    exact_request_echo,
    expected_provider_identity,
    actual_provider_identity,
    resolved_route_identity;
    implementation_capability = true,
)
    expected_request isa _ConversionBindingRequest ||
        throw(DataTypeError("conversion binding request is missing or partial"))
    exact_request_echo isa _ConversionBindingRequest ||
        throw(DataTypeError("conversion binding request echo is missing or partial"))
    expected_provider = _require_data_type_identity(
        expected_provider_identity,
        "expected provider identity",
    )
    actual_provider =
        _require_data_type_identity(actual_provider_identity, "actual provider identity")
    _conversion_requests_match(expected_request, exact_request_echo) ||
        throw(DataTypeError("conversion binding request echo mismatch"))
    expected_provider == actual_provider ||
        throw(DataTypeError("data-type binding provider identity mismatch"))
    _conversion_tuple_is_supported(expected_request) ||
        throw(DataTypeError("an unsupported conversion tuple returned a successful route"))
    resolved_route_identity isa ResolvedConversionRouteIdentity ||
        throw(DataTypeError("resolved conversion route identity is missing or partial"))
    expected_route = _resolved_conversion_route_identity(expected_request.destination_dtype)
    _resolved_route_is_exact(expected_route, resolved_route_identity) ||
        throw(DataTypeError("resolved conversion asset or route identity is not exact"))
    capability =
        _require_boolean(implementation_capability, "conversion implementation capability")
    capability || return _refused_data_type_binding(
        _ConversionBindingResult,
        :implementation_capability_false,
    )
    route_id = resolved_route_identity.route_identity.route_id
    binding = _register_data_type_binding(
        _ConversionBinding{route_id}(_DATA_TYPE_BINDING_ADMISSION_TOKEN),
    )
    result = _ConversionBindingResult(
        exact_request_echo,
        actual_provider,
        resolved_route_identity,
        binding,
    )
    return _supported_data_type_binding(result)
end

function _resolve_conversion_binding(
    request;
    provider_identity,
    implementation_capability = true,
)
    request isa _ConversionBindingRequest ||
        throw(DataTypeError("conversion binding request is missing or partial"))
    provider = _require_data_type_identity(provider_identity, "provider identity")
    _require_boolean(implementation_capability, "conversion implementation capability")
    _conversion_tuple_is_supported(request) || return _refused_data_type_binding(
        _ConversionBindingResult,
        :conversion_tuple_unsupported,
    )
    resolved_route = _resolved_conversion_route_identity(request.destination_dtype)
    return _admit_conversion_binding_result(
        request,
        request,
        provider,
        provider,
        resolved_route;
        implementation_capability = implementation_capability,
    )
end

function _admit_finite_validation_binding_result(
    expected_request,
    exact_request_echo,
    expected_provider_identity,
    actual_provider_identity,
    resolved_rule_reference;
    implementation_capability = true,
)
    expected_request isa _FiniteValidationBindingRequest ||
        throw(DataTypeError("finite-validation binding request is missing or partial"))
    exact_request_echo isa _FiniteValidationBindingRequest ||
        throw(DataTypeError("finite-validation binding request echo is missing or partial"))
    expected_provider = _require_data_type_identity(
        expected_provider_identity,
        "expected provider identity",
    )
    actual_provider =
        _require_data_type_identity(actual_provider_identity, "actual provider identity")
    _finite_validation_requests_match(expected_request, exact_request_echo) ||
        throw(DataTypeError("finite-validation binding request echo mismatch"))
    expected_provider == actual_provider ||
        throw(DataTypeError("data-type binding provider identity mismatch"))
    resolved_rule_reference isa AbstractString ||
        throw(DataTypeError("finite-validation resolved rule reference is missing"))
    resolved_rule_reference == _FINITE_VALIDATION_RULE_REFERENCE ||
        throw(DataTypeError("finite-validation resolved rule reference mismatch"))
    capability = _require_boolean(
        implementation_capability,
        "finite-validation implementation capability",
    )
    expected_request.dtype === FP16 && return _refused_data_type_binding(
        _FiniteValidationBindingResult,
        :fp16_finite_validation_deferred;
        authority_reference = _FP16_FINITE_VALIDATION_DEFERRED_REFERENCE,
    )
    capability || return _refused_data_type_binding(
        _FiniteValidationBindingResult,
        :implementation_capability_false,
    )
    binding = _register_data_type_binding(
        _FiniteValidationBinding{expected_request.dtype}(
            _DATA_TYPE_BINDING_ADMISSION_TOKEN,
        ),
    )
    result = _FiniteValidationBindingResult(
        exact_request_echo,
        actual_provider,
        String(resolved_rule_reference),
        binding,
    )
    return _supported_data_type_binding(result)
end

function _resolve_finite_validation_binding(
    request;
    provider_identity,
    implementation_capability = true,
)
    request isa _FiniteValidationBindingRequest ||
        throw(DataTypeError("finite-validation binding request is missing or partial"))
    provider = _require_data_type_identity(provider_identity, "provider identity")
    return _admit_finite_validation_binding_result(
        request,
        request,
        provider,
        provider,
        _FINITE_VALIDATION_RULE_REFERENCE;
        implementation_capability = implementation_capability,
    )
end
