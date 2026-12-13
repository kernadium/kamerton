const STRICT_MATH_FIXTURE_SOURCE_PATH = "canonical-reference/tests/fixtures/strict_math/strict-math-kats.json"
const STRICT_MATH_FIXTURE_SCHEMA_VERSION = "kamerton.strict-math-kats.v1"
const _STRICT_MATH_FIXTURE_LOCAL_PATH =
    joinpath(@__DIR__, "fixtures", "strict-math-kats.json")

"""Runtime identity of the parsed strict-math fixture; KAT values are checked independently."""
struct StrictMathFixtureIdentity
    source_path::String
    byte_count::Int
    sha256::String
    schema_version::String
end

struct _StrictUnaryFixtureRow
    input_bits::UInt32
    expected_bits::Union{Nothing,UInt32}
    expected_class::Symbol
end

struct _StrictDivisionFixtureRow
    numerator_bits::UInt32
    denominator_bits::UInt32
    expected_bits::Union{Nothing,UInt32}
    expected_class::Symbol
end

struct _StrictMathFixture
    identity::StrictMathFixtureIdentity
    division_rows::Tuple
    logarithm_rows::Tuple
    square_root_rows::Tuple
end

const _AUTHENTICATED_STRICT_MATH_FIXTURE = Ref{Union{Nothing,_StrictMathFixture}}(nothing)

function _fixture_member(object::_JsonObject, name::String)
    for member in object.members
        member.first == name && return member.second
    end
    throw(StrictMathFixtureError("strict-math fixture is missing property $name"))
end

function _fixture_optional_member(object::_JsonObject, name::String)
    for member in object.members
        member.first == name && return member.second
    end
    return nothing
end

function _compact_fixture_json(payload::AbstractVector{UInt8})
    compact = UInt8[]
    sizehint!(compact, length(payload))
    inside_string = false
    escaped = false
    for byte in payload
        if inside_string
            push!(compact, byte)
            if escaped
                escaped = false
            elseif byte == UInt8('\\')
                escaped = true
            elseif byte == UInt8('"')
                inside_string = false
            end
        elseif byte == UInt8('"')
            push!(compact, byte)
            inside_string = true
        elseif byte in (UInt8(' '), UInt8('\t'), UInt8('\r'), UInt8('\n'))
            continue
        else
            push!(compact, byte)
        end
    end
    !inside_string && !escaped ||
        throw(StrictMathFixtureError("strict-math fixture contains an unterminated string"))
    return compact
end

function _parse_fixture_document(payload::AbstractVector{UInt8})
    compact = _compact_fixture_json(payload)
    try
        document = _parse_json(compact)
        document isa _JsonObject ||
            throw(StrictMathFixtureError("strict-math fixture root must be an object"))
        return document
    catch error
        error isa StrictMathFixtureError && rethrow()
        throw(
            StrictMathFixtureError(
                "strict-math fixture is not strict duplicate-free JSON: $(sprint(showerror, error))",
            ),
        )
    end
end

function _fixture_string(value, role::String)
    value isa AbstractString ||
        throw(StrictMathFixtureError("strict-math fixture $role must be a string"))
    return String(value)::String
end

function _fixture_bits(value, role::String)
    text = _fixture_string(value, role)
    occursin(r"^[0-9a-f]{8}\z", text) || throw(
        StrictMathFixtureError(
            "strict-math fixture $role must be eight lowercase hexadecimal digits",
        ),
    )
    return parse(UInt32, text; base = 16)
end

function _fixture_expected(row::_JsonObject)
    expected = _fixture_member(row, "expected")
    expected isa _JsonObject || throw(
        StrictMathFixtureError("strict-math fixture expected value must be an object"),
    )
    class_text = _fixture_string(_fixture_member(expected, "class"), "expected class")
    expected_class = Symbol(class_text)
    expected_class in (:finite, :positive_infinity, :negative_infinity, :nan) ||
        throw(StrictMathFixtureError("strict-math fixture expected class is unknown"))
    flags = _fixture_member(expected, "flags")
    flags isa Integer && !(flags isa Bool) && 0 <= flags <= 3 ||
        throw(StrictMathFixtureError("strict-math fixture flags are outside [0,3]"))
    bits_value = _fixture_optional_member(expected, "bits")
    if expected_class === :finite
        bits_value === nothing && throw(
            StrictMathFixtureError(
                "finite strict-math fixture row must contain expected bits",
            ),
        )
        return _fixture_bits(bits_value, "expected bits"), expected_class
    end
    bits_value === nothing || throw(
        StrictMathFixtureError(
            "nonfinite strict-math fixture row must not contain finite bits",
        ),
    )
    return nothing, expected_class
end

function _fixture_rows(
    operations::_JsonObject,
    operation::String,
    expected_count::Int;
    require_identifiers::Bool = false,
)
    rows = _fixture_member(operations, operation)
    rows isa AbstractVector ||
        throw(StrictMathFixtureError("strict-math fixture $operation must be an array"))
    length(rows) == expected_count || throw(
        StrictMathFixtureError(
            "strict-math fixture $operation row denominator is incomplete",
        ),
    )
    identifiers = Set{String}()
    for row in rows
        row isa _JsonObject || throw(
            StrictMathFixtureError("strict-math fixture $operation row must be an object"),
        )
        if require_identifiers
            identifier = _fixture_string(_fixture_member(row, "id"), "$operation row id")
            !isempty(identifier) && !(identifier in identifiers) || throw(
                StrictMathFixtureError(
                    "strict-math fixture $operation row identities must be unique and nonempty",
                ),
            )
            push!(identifiers, identifier)
        end
    end
    return rows
end

function _parse_unary_fixture_rows(
    operations::_JsonObject,
    operation::String,
    expected_count::Int,
)
    parsed = _StrictUnaryFixtureRow[]
    for row in _fixture_rows(operations, operation, expected_count)
        expected_bits, expected_class = _fixture_expected(row)
        push!(
            parsed,
            _StrictUnaryFixtureRow(
                _fixture_bits(_fixture_member(row, "input_bits"), "$operation input bits"),
                expected_bits,
                expected_class,
            ),
        )
    end
    return Tuple(parsed)
end

function _parse_division_fixture_rows(operations::_JsonObject)
    parsed = _StrictDivisionFixtureRow[]
    for row in _fixture_rows(operations, "div32", 10; require_identifiers = true)
        expected_bits, expected_class = _fixture_expected(row)
        push!(
            parsed,
            _StrictDivisionFixtureRow(
                _fixture_bits(
                    _fixture_member(row, "numerator_bits"),
                    "div32 numerator bits",
                ),
                _fixture_bits(
                    _fixture_member(row, "denominator_bits"),
                    "div32 denominator bits",
                ),
                expected_bits,
                expected_class,
            ),
        )
    end
    return Tuple(parsed)
end

function _authenticate_strict_math_fixture(payload::AbstractVector{UInt8})
    observed_sha256 = bytes2hex(sha256(payload))
    root = _parse_fixture_document(payload)
    schema_version =
        _fixture_string(_fixture_member(root, "schema_version"), "schema_version")
    schema_version == STRICT_MATH_FIXTURE_SCHEMA_VERSION || throw(
        StrictMathFixtureError("strict-math fixture has an unexpected schema version"),
    )
    operations = _fixture_member(root, "operations")
    operations isa _JsonObject ||
        throw(StrictMathFixtureError("strict-math fixture operations must be an object"))
    identity = StrictMathFixtureIdentity(
        STRICT_MATH_FIXTURE_SOURCE_PATH,
        length(payload),
        observed_sha256,
        schema_version,
    )
    return _StrictMathFixture(
        identity,
        _parse_division_fixture_rows(operations),
        _parse_unary_fixture_rows(operations, "log32", 19),
        _parse_unary_fixture_rows(operations, "sqrt32", 17),
    )
end

function _load_strict_math_fixture()
    isfile(_STRICT_MATH_FIXTURE_LOCAL_PATH) || throw(
        StrictMathFixtureError(
            "retained strict-math fixture is absent from the Julia package",
        ),
    )
    return _authenticate_strict_math_fixture(read(_STRICT_MATH_FIXTURE_LOCAL_PATH))
end

"""Return the exact retained fixture identity authenticated for this process."""
function strict_math_fixture_identity()
    fixture = _AUTHENTICATED_STRICT_MATH_FIXTURE[]
    fixture === nothing && throw(
        StrictMathFixtureError(
            "strict-math fixture has not been authenticated for this process",
        ),
    )
    return fixture.identity
end
