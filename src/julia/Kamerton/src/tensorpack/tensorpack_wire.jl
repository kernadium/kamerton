"""Reflected CRC-32/ISO-HDLC remainders of every byte: eight polynomial shifts each."""
function _crc32_iso_hdlc_table()
    table = Vector{UInt32}(undef, 256)
    for byte = 0:255
        crc = UInt32(byte)
        for _ = 1:8
            mask = -(crc & UInt32(1))
            crc = xor(crc >> 1, UInt32(0xedb88320) & mask)
        end
        table[byte+1] = crc
    end
    return Tuple(table)
end

const _CRC32_ISO_HDLC_TABLE = _crc32_iso_hdlc_table()

function _crc32_iso_hdlc(payload)
    crc = UInt32(0xffffffff)
    for byte in payload
        crc = xor(crc >> 8, _CRC32_ISO_HDLC_TABLE[Int(xor(crc, UInt32(byte))&0xff)+1])
    end
    return xor(crc, UInt32(0xffffffff))
end

function _append_u16!(bytes::Vector{UInt8}, value::Integer)
    for shift in (0, 8)
        push!(bytes, UInt8((value >> shift) & 0xff))
    end
end

function _append_u32!(bytes::Vector{UInt8}, value::Integer)
    for shift in (0, 8, 16, 24)
        push!(bytes, UInt8((value >> shift) & 0xff))
    end
end

function _append_u64!(bytes::Vector{UInt8}, value::Integer)
    for shift in (0, 8, 16, 24, 32, 40, 48, 56)
        push!(bytes, UInt8((value >> shift) & 0xff))
    end
end

function _read_u16(bytes::AbstractVector{UInt8}, position::Int)
    return UInt16(bytes[position]) | (UInt16(bytes[position+1]) << 8)
end

function _read_u32(bytes::AbstractVector{UInt8}, position::Int)
    value = UInt32(0)
    for offset = 0:3
        value |= UInt32(bytes[position+offset]) << (8 * offset)
    end
    return value
end

function _read_u64(bytes::AbstractVector{UInt8}, position::Int)
    value = UInt64(0)
    for offset = 0:7
        value |= UInt64(bytes[position+offset]) << (8 * offset)
    end
    return value
end
