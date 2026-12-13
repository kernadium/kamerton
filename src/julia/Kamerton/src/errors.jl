"""Base exception for a correctly declined, unsupported capability."""
struct CapabilityRefused <: Exception
    message::String
end

Base.showerror(io::IO, error::CapabilityRefused) = print(io, error.message)

struct ConfigurationError <: Exception
    message::String
end

Base.showerror(io::IO, error::ConfigurationError) = print(io, error.message)

struct RandomInputError <: Exception
    message::String
end

Base.showerror(io::IO, error::RandomInputError) = print(io, error.message)

"""The complete bounded PRNG-001 normal window contained no accepted pair."""
struct NormalSamplerWindowExhausted <: Exception end

Base.showerror(io::IO, ::NormalSamplerWindowExhausted) =
    print(io, "normal_sampler_window_exhausted")

"""The retained strict-math fixture is absent, substituted, or structurally invalid."""
struct StrictMathFixtureError <: Exception
    message::String
end

Base.showerror(io::IO, error::StrictMathFixtureError) = print(io, error.message)

"""A complete fp32 parameter or reset candidate could not be privately admitted."""
struct ParameterRegistryError <: Exception
    message::String
end

Base.showerror(io::IO, error::ParameterRegistryError) = print(io, error.message)

struct DataTypeError <: Exception
    code::Symbol
    message::String
end

DataTypeError(message::String) = DataTypeError(:invalid_dtype_operation, message)

Base.showerror(io::IO, error::DataTypeError) = print(io, error.message)

"""A candidate LAYOUT-001 tensor descriptor failed admission."""
struct TensorViewError <: Exception
    code::Symbol
    message::String
end

Base.showerror(io::IO, error::TensorViewError) = print(io, error.code, ": ", error.message)

"""A graph operator rejected an input before producing an observable result."""
struct OperatorError <: Exception
    code::Symbol
    message::String
end

Base.showerror(io::IO, error::OperatorError) = print(io, error.code, ": ", error.message)

"""An engine-owned graph, cache, capability, or state transition was refused."""
struct EngineError <: Exception
    code::Symbol
    message::String
end

Base.showerror(io::IO, error::EngineError) = print(io, error.code, ": ", error.message)

"""An optimizer state, persistence, reset, or update transaction was refused."""
struct OptimizerError <: Exception
    code::Symbol
    message::String
end

Base.showerror(io::IO, error::OptimizerError) = print(io, error.code, ": ", error.message)

"""A diagnostic input, evidence cell, reset plan, or completed-reset proof was refused."""
struct DiagnosticError <: Exception
    code::Symbol
    message::String
    error_id::Union{Nothing,String}
end

DiagnosticError(code::Symbol, message::AbstractString) =
    DiagnosticError(code, String(message), nothing)

Base.showerror(io::IO, error::DiagnosticError) = print(
    io,
    error.error_id === nothing ? String(error.code) : error.error_id,
    ": ",
    error.message,
)

struct TensorPackFormatError <: Exception
    message::String
end

Base.showerror(io::IO, error::TensorPackFormatError) = print(io, error.message)

struct TensorPackResourceError <: Exception
    message::String
end

Base.showerror(io::IO, error::TensorPackResourceError) = print(io, error.message)

"""A runner request, dispatch, batch, cancellation, or publication contract was refused."""
struct RunnerError <: Exception
    code::Symbol
    message::String
end

Base.showerror(io::IO, error::RunnerError) = print(io, error.code, ": ", error.message)
