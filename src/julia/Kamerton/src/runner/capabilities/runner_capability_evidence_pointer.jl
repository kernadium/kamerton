function _runner_decode_pointer_segment(segment::AbstractString)
    occursin(r"~(?:[^01]|$)", segment) && throw(
        RunnerError(
            :invalid_result,
            "capability evidence JSON pointer has an invalid escape",
        ),
    )
    return String(replace(replace(segment, "~1" => "/"), "~0" => "~"))
end

function _runner_resolve_json_pointer(document, pointer::String)
    startswith(pointer, "/") || throw(
        RunnerError(
            :invalid_result,
            "capability evidence reference must be a non-root RFC 6901 pointer",
        ),
    )
    current = document
    for encoded in split(pointer[2:end], "/"; keepempty = true)
        segment = _runner_decode_pointer_segment(encoded)
        if current isa _JsonObject
            current = _runner_capability_member(current, segment)
        elseif current isa Vector
            occursin(r"^(?:0|[1-9][0-9]*)$", segment) || throw(
                RunnerError(
                    :invalid_result,
                    "capability evidence pointer array index is noncanonical",
                ),
            )
            index = try
                parse(Int, segment) + 1
            catch
                throw(
                    RunnerError(
                        :invalid_result,
                        "capability evidence pointer index overflows",
                    ),
                )
            end
            1 <= index <= length(current) || throw(
                RunnerError(
                    :invalid_result,
                    "capability evidence pointer index is outside its array",
                ),
            )
            current = current[index]
        else
            throw(
                RunnerError(
                    :invalid_result,
                    "capability evidence pointer crosses a scalar",
                ),
            )
        end
    end
    return current
end

function _runner_capability_predicate_reference(value, role::String)
    record = _runner_closed_object(value, ("predicate_id", "predicate_value"), role)
    return (
        predicate_id = _runner_capability_nonblank(
            record["predicate_id"],
            "$role predicate_id",
        ),
        predicate_value = _runner_capability_boolean(
            record["predicate_value"],
            "$role predicate_value",
        ),
    )
end
