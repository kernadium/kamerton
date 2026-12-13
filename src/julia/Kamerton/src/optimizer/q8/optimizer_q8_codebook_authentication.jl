const _Q8_CODEBOOKS =
    Ref{Union{Nothing,Tuple{NTuple{256,Float32},NTuple{256,Float32}}}}(nothing)
const _Q8_CODEBOOK_LOCK = ReentrantLock()

function _q8_codebooks()
    cached = _Q8_CODEBOOKS[]
    cached === nothing || return cached
    return lock(_Q8_CODEBOOK_LOCK) do
        cached = _Q8_CODEBOOKS[]
        cached === nothing || return cached
        signed = _signed_q8_codebook()
        unsigned = _unsigned_q8_codebook()
        result = _authenticate_q8_codebooks(signed, unsigned)
        _Q8_CODEBOOKS[] = result
        return result
    end
end

function _authenticate_q8_codebooks(signed, unsigned)
    length(signed) == 256 &&
    length(unsigned) == 256 &&
    bytes2hex(sha256(_q8_codebook_bytes(signed))) == _SIGNED_Q8_SHA256 &&
    bytes2hex(sha256(_q8_codebook_bytes(unsigned))) == _UNSIGNED_Q8_SHA256 || throw(
        OptimizerError(
            :q8_codebook_authentication_failed,
            "retained q8 codebooks do not match OPT-STATE-001",
        ),
    )
    return Tuple(Float32(value) for value in signed),
    Tuple(Float32(value) for value in unsigned)
end

function _q8_codebook_bytes(values)
    bytes = Vector{UInt8}(undef, 4 * length(values))
    for index in eachindex(values)
        _write_float32!(bytes, index, values[index])
    end
    return bytes
end
