import Logging, StyledStrings
using SHA
const KAMERTON_REACTANT_DEPRECATION_GUARD = let
    marker = "KAMERTON_REACTANT_DEPRECATION_BOUNDARY\n"
    known =
        "WARNING: Wrapping `Vararg` directly in UnionAll is deprecated (wrap the tuple instead).\n" *
        "You may need to write `f(x::Vararg{T})` rather than `f(x::Vararg{<:T})` or `f(x::Vararg{T}) where T` instead of `f(x::Vararg{T} where T)`.\n" *
        "To make this warning an error, and hence obtain a stack trace, use `julia --depwarn=error`.\n"
    deprecation =
        r"(?im)^WARNING: .*deprecat|^\s*[│└]\s*caller\s*=|^To make this warning an error"
    root = normpath(joinpath(@__DIR__, "..", "..", ".."))
    directory = mkpath(joinpath(root, "build", "julia-deprecation-guards"))
    evidence, capture = mktemp(directory; cleanup = false)
    original_stderr = stderr
    redirect_stderr(capture)
    atexit() do exit_code
        valid = false
        try
            Base.Libc.flush_cstdio()
            flush(capture)
            raw = read(evidence, String)
            phases = split(raw, marker)
            valid =
                length(phases) == 2 &&
                length(split(first(phases), known)) == 2 &&
                !occursin(deprecation, replace(first(phases), known => ""; count = 1)) &&
                !occursin(deprecation, last(phases))
            redirect_stderr(original_stderr)
            # Do not inject a validated child's preload warning into its parent's own phase.
            replay = valid ? replace(first(phases), known => ""; count = 1) : raw
            valid && (replay *= last(phases))
            write(original_stderr, replay)
        finally
            redirect_stderr(original_stderr)
            println(original_stderr, "REACTANT_LOAD_GUARD valid=", valid, " raw=", evidence)
            iszero(exit_code) && !valid && exit(1)
        end
    end
    options = Base.JLOptions()
    VERSION == v"1.13.4" &&
    (options.depwarn, options.startupfile, options.use_compiled_modules) == (1, 2, 0) ||
        error("guard needs Julia 1.13.4, no startup/cache, depwarn=yes")
    (; path = abspath(@__FILE__), root = @__DIR__, marker)
end
using Pkg
using LazyArtifacts
using Reactant
let guard = KAMERTON_REACTANT_DEPRECATION_GUARD
    vendor_source = joinpath(dirname(pathof(Reactant)), "Enzyme.jl")
    Base.pkgversion(Reactant) == v"0.2.312" &&
    !islink(vendor_source) &&
    bytes2hex(sha256(read(vendor_source))) ==
    "673ee381a8c73ac89f2396d1e2ca54d143222fcaa6438e22076aac99104b88c1" ||
        error("Reactant deprecation exception identity changed")
    any(values(Base.loaded_modules)) do loaded
        source = pathof(loaded)
        source !== nothing && startswith(abspath(source), guard.root * "/")
    end && error("own module loaded before Reactant deprecation boundary")
    print(stderr, guard.marker)
    flush(stderr)
end
