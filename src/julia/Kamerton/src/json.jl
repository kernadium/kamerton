struct _JsonObject
    members::Vector{Pair{String,Any}}
end

mutable struct _JsonParser
    bytes::Vector{UInt8}
    position::Int
end

function _parse_json(payload::AbstractVector{UInt8})
    bytes = Vector{UInt8}(payload)
    text = String(copy(bytes))
    isvalid(text) || throw(ConfigurationError("configuration must be strict UTF-8 JSON"))
    parser = _JsonParser(bytes, 1)
    _skip_json_whitespace!(parser)
    value = _parse_json_value!(parser)
    _skip_json_whitespace!(parser)
    parser.position > length(bytes) ||
        throw(ConfigurationError("configuration JSON contains trailing bytes"))
    return value
end

function _parse_json_value!(parser::_JsonParser)
    _skip_json_whitespace!(parser)
    parser.position <= length(parser.bytes) ||
        throw(ConfigurationError("configuration JSON is truncated"))
    byte = parser.bytes[parser.position]
    if byte == UInt8('{')
        return _parse_json_object!(parser)
    elseif byte == UInt8('[')
        return _parse_json_array!(parser)
    elseif byte == UInt8('"')
        return _parse_json_string!(parser)
    elseif byte == UInt8('t')
        _consume_literal!(parser, "true")
        return true
    elseif byte == UInt8('f')
        _consume_literal!(parser, "false")
        return false
    elseif byte == UInt8('n')
        _consume_literal!(parser, "null")
        return nothing
    elseif byte == UInt8('-') || UInt8('0') <= byte <= UInt8('9')
        return _parse_json_number!(parser)
    end
    throw(ConfigurationError("configuration JSON has an invalid token"))
end

function _parse_json_object!(parser::_JsonParser)
    parser.position += 1
    members = Pair{String,Any}[]
    names = Set{String}()
    _skip_json_whitespace!(parser)
    if _consume_if!(parser, UInt8('}'))
        return _JsonObject(members)
    end
    while true
        _skip_json_whitespace!(parser)
        _current_byte(parser) == UInt8('"') ||
            throw(ConfigurationError("configuration object key must be a string"))
        name = _parse_json_string!(parser)
        name in names && throw(ConfigurationError("duplicate configuration field: $name"))
        push!(names, name)
        _skip_json_whitespace!(parser)
        _consume_exact!(parser, UInt8(':'))
        push!(members, name => _parse_json_value!(parser))
        _skip_json_whitespace!(parser)
        _consume_if!(parser, UInt8('}')) && return _JsonObject(members)
        _consume_exact!(parser, UInt8(','))
    end
end

function _parse_json_array!(parser::_JsonParser)
    parser.position += 1
    values = Any[]
    _skip_json_whitespace!(parser)
    _consume_if!(parser, UInt8(']')) && return values
    while true
        push!(values, _parse_json_value!(parser))
        _skip_json_whitespace!(parser)
        _consume_if!(parser, UInt8(']')) && return values
        _consume_exact!(parser, UInt8(','))
    end
end

function _skip_json_whitespace!(parser::_JsonParser)
    while parser.position <= length(parser.bytes) &&
          parser.bytes[parser.position] in (0x20, 0x09, 0x0a, 0x0d)
        parser.position += 1
    end
    return nothing
end

function _parse_json_string!(parser::_JsonParser)
    _consume_exact!(parser, UInt8('"'))
    output = IOBuffer()
    while parser.position <= length(parser.bytes)
        byte = parser.bytes[parser.position]
        parser.position += 1
        if byte == UInt8('"')
            value = String(take!(output))
            isvalid(value) ||
                throw(ConfigurationError("configuration string is invalid UTF-8"))
            return value
        elseif byte == UInt8('\\')
            _parse_json_escape!(parser, output)
        elseif byte < 0x20
            throw(ConfigurationError("configuration string contains an unescaped control"))
        else
            write(output, byte)
        end
    end
    throw(ConfigurationError("configuration string is truncated"))
end

function _parse_json_escape!(parser::_JsonParser, output::IO)
    escaped = _current_byte(parser)
    parser.position += 1
    replacements = Dict(
        UInt8('"') => UInt8('"'),
        UInt8('\\') => UInt8('\\'),
        UInt8('/') => UInt8('/'),
        UInt8('b') => 0x08,
        UInt8('f') => 0x0c,
        UInt8('n') => 0x0a,
        UInt8('r') => 0x0d,
        UInt8('t') => 0x09,
    )
    if haskey(replacements, escaped)
        write(output, replacements[escaped])
        return
    end
    escaped == UInt8('u') ||
        throw(ConfigurationError("invalid configuration string escape"))
    first_code_unit = _parse_hex_code_unit!(parser)
    codepoint = UInt32(first_code_unit)
    if 0xd800 <= first_code_unit <= 0xdbff
        _consume_exact!(parser, UInt8('\\'))
        _consume_exact!(parser, UInt8('u'))
        second_code_unit = _parse_hex_code_unit!(parser)
        0xdc00 <= second_code_unit <= 0xdfff ||
            throw(ConfigurationError("invalid JSON surrogate pair"))
        codepoint =
            0x10000 +
            (UInt32(first_code_unit) - 0xd800) * 0x400 +
            (UInt32(second_code_unit) - 0xdc00)
    elseif 0xdc00 <= first_code_unit <= 0xdfff
        throw(ConfigurationError("unpaired JSON low surrogate"))
    end
    print(output, Char(codepoint))
end

function _parse_hex_code_unit!(parser::_JsonParser)
    parser.position + 3 <= length(parser.bytes) ||
        throw(ConfigurationError("truncated JSON Unicode escape"))
    value = UInt16(0)
    for _ = 1:4
        byte = parser.bytes[parser.position]
        parser.position += 1
        digit = if UInt8('0') <= byte <= UInt8('9')
            byte - UInt8('0')
        elseif UInt8('a') <= byte <= UInt8('f')
            byte - UInt8('a') + 10
        elseif UInt8('A') <= byte <= UInt8('F')
            byte - UInt8('A') + 10
        else
            throw(ConfigurationError("invalid JSON Unicode escape"))
        end
        value = (value << 4) | digit
    end
    return value
end

function _parse_json_number!(parser::_JsonParser)
    start = parser.position
    bytes = parser.bytes
    _consume_json_integer!(parser, bytes)
    fractional, exponential = _consume_json_number_suffix!(parser, bytes)
    token = String(bytes[start:(parser.position-1)])
    if !fractional && !exponential
        return parse(BigInt, token)
    end
    value = try
        parse(Float64, token)
    catch
        throw(ConfigurationError("configuration number is not binary64"))
    end
    isfinite(value) || throw(ConfigurationError("configuration number must be finite"))
    return value
end

function _consume_digits!(parser::_JsonParser, require_one::Bool)
    start = parser.position
    while parser.position <= length(parser.bytes) &&
          UInt8('0') <= parser.bytes[parser.position] <= UInt8('9')
        parser.position += 1
    end
    require_one &&
        parser.position == start &&
        throw(ConfigurationError("JSON number is missing digits"))
end

function _consume_literal!(parser::_JsonParser, literal::String)
    literal_bytes = codeunits(literal)
    last = parser.position + length(literal_bytes) - 1
    last <= length(parser.bytes) || throw(ConfigurationError("truncated JSON literal"))
    parser.bytes[parser.position:last] == literal_bytes ||
        throw(ConfigurationError("invalid JSON literal"))
    parser.position = last + 1
end

function _consume_if!(parser::_JsonParser, expected::UInt8)
    if parser.position <= length(parser.bytes) && parser.bytes[parser.position] == expected
        parser.position += 1
        return true
    end
    return false
end

function _consume_exact!(parser::_JsonParser, expected::UInt8)
    _consume_if!(parser, expected) ||
        throw(ConfigurationError("configuration JSON has invalid punctuation"))
end

function _current_byte(parser::_JsonParser)
    parser.position <= length(parser.bytes) ||
        throw(ConfigurationError("configuration JSON is truncated"))
    return parser.bytes[parser.position]
end

function _canonical_json(value)
    output = IOBuffer()
    _write_canonical_json(output, value)
    return take!(output)
end

function _write_canonical_json(output::IO, value)
    if value === nothing
        print(output, "null")
    elseif value isa Bool
        _write_canonical_boolean(output, value)
    elseif value isa Integer
        print(output, value)
    elseif value isa AbstractFloat
        print(output, _jcs_number(Float64(value)))
    elseif value isa AbstractString
        _write_json_string(output, String(value))
    elseif value isa AbstractVector || value isa Tuple
        _write_canonical_array(output, value)
    elseif value isa _JsonObject
        _write_canonical_object(output, value.members)
    elseif value isa AbstractDict
        _write_canonical_dictionary(output, value)
    else
        throw(ConfigurationError("value cannot be represented as RFC 8785 JSON"))
    end
end

function _write_canonical_boolean(output, value)
    print(output, value ? "true" : "false")
    return nothing
end

function _write_canonical_object(output::IO, members::Vector{Pair{String,Any}})
    sorted_members =
        sort(copy(members); lt = (left, right) -> _utf16_less(left.first, right.first))
    write(output, UInt8('{'))
    for (index, member) in enumerate(sorted_members)
        index > 1 && write(output, UInt8(','))
        _write_json_string(output, member.first)
        write(output, UInt8(':'))
        _write_canonical_json(output, member.second)
    end
    write(output, UInt8('}'))
end

function _utf16_less(left::String, right::String)
    left_units = transcode(UInt16, left)
    right_units = transcode(UInt16, right)
    for index = 1:min(length(left_units), length(right_units))
        left_units[index] == right_units[index] ||
            return left_units[index] < right_units[index]
    end
    return length(left_units) < length(right_units)
end

function _write_json_string(output::IO, value::String)
    write(output, UInt8('"'))
    for character in value
        codepoint = UInt32(character)
        if character == '"'
            print(output, "\\\"")
        elseif character == '\\'
            print(output, "\\\\")
        elseif character == '\b'
            print(output, "\\b")
        elseif character == '\t'
            print(output, "\\t")
        elseif character == '\n'
            print(output, "\\n")
        elseif character == '\f'
            print(output, "\\f")
        elseif character == '\r'
            print(output, "\\r")
        elseif codepoint < 0x20
            print(output, "\\u", lowercase(string(codepoint; base = 16, pad = 4)))
        else
            print(output, character)
        end
    end
    write(output, UInt8('"'))
end

function _jcs_number(value::Float64)
    isfinite(value) || throw(ConfigurationError("non-finite JSON number"))
    value == 0.0 && return "0"
    negative = signbit(value)
    raw = Base.Ryu.writeshortest(abs(value))
    exponent_split = split(raw, ('e', 'E'); limit = 2)
    mantissa = exponent_split[1]
    explicit_exponent = length(exponent_split) == 2 ? parse(Int, exponent_split[2]) : 0
    decimal_index = findfirst(==('.'), mantissa)
    fractional_digit_count = isnothing(decimal_index) ? 0 : length(mantissa) - decimal_index
    all_digits = replace(mantissa, "." => "")
    leading = findfirst(!=('0'), all_digits)
    isnothing(leading) && return "0"
    significant = all_digits[leading:end]
    trailing_count = 0
    while length(significant) > 1 && endswith(significant, "0")
        significant = significant[1:(end-1)]
        trailing_count += 1
    end
    scale = explicit_exponent - fractional_digit_count + trailing_count
    scientific_exponent = scale + length(significant) - 1
    rendered = _render_jcs_significant_digits(significant, scientific_exponent)
    return negative ? "-" * rendered : rendered
end

function _consume_json_integer!(parser, bytes)
    bytes[parser.position] == UInt8('-') && (parser.position += 1)
    parser.position <= length(bytes) || throw(ConfigurationError("truncated JSON number"))
    if bytes[parser.position] == UInt8('0')
        parser.position += 1
        if parser.position <= length(bytes) &&
           UInt8('0') <= bytes[parser.position] <= UInt8('9')
            throw(ConfigurationError("JSON number has a leading zero"))
        end
    else
        _consume_digits!(parser, true)
    end
    return nothing
end

function _consume_json_number_suffix!(parser, bytes)
    fractional = false
    if parser.position <= length(bytes) && bytes[parser.position] == UInt8('.')
        fractional = true
        parser.position += 1
        _consume_digits!(parser, true)
    end
    exponential = false
    if parser.position <= length(bytes) &&
       bytes[parser.position] in (UInt8('e'), UInt8('E'))
        exponential = true
        parser.position += 1
        if parser.position <= length(bytes) &&
           bytes[parser.position] in (UInt8('+'), UInt8('-'))
            parser.position += 1
        end
        _consume_digits!(parser, true)
    end
    return (fractional, exponential)
end

function _write_canonical_array(output, value)
    write(output, UInt8('['))
    for (index, element) in enumerate(value)
        index > 1 && write(output, UInt8(','))
        _write_canonical_json(output, element)
    end
    write(output, UInt8(']'))
    return nothing
end

function _write_canonical_dictionary(output, value)
    members = Pair{String,Any}[String(key) => item for (key, item) in value]
    _write_canonical_object(output, members)
    return nothing
end

function _render_jcs_significant_digits(significant, scientific_exponent)
    rendered = if -6 <= scientific_exponent < 21
        position = scientific_exponent + 1
        if position <= 0
            "0." * repeat("0", -position) * significant
        elseif position >= length(significant)
            significant * repeat("0", position - length(significant))
        else
            significant[1:position] * "." * significant[(position+1):end]
        end
    else
        coefficient =
            length(significant) == 1 ? significant :
            significant[1:1] * "." * significant[2:end]
        exponent_sign = scientific_exponent >= 0 ? "+" : ""
        coefficient * "e" * exponent_sign * string(scientific_exponent)
    end
    return rendered
end
