# In-process unit tests for the standalone Julia source-audit parser (source_audit.jl).
using Base64

const _SOURCE_AUDIT_METRICS_SAMPLE = """
using Test
import Base

\"\"\"Docstring excluded from code lines.\"\"\"
struct MetricBox
    value::Int
end

# Comment excluded from code lines.
function branchy(xs, flag)
    total = 0
    if flag && !isempty(xs)
        for x in xs
            total += x > 0 ? x : 0
        end
    elseif !flag || isempty(xs)
        while total < 1
            total += 1
        end
    end
    nested = x -> (x > 0 ? x : -x)
    quoted = quote
        if true
            1
        end
    end
    return nested(total)
end
"""

const _SOURCE_AUDIT_DEPS_SAMPLE = """
using Base: abs
include("static_child.jl")
include(dynamic_path)
eval(:(1 + 1))
@eval const DYNAMIC_FLAG = true

const K = Kamerton
const NON_ALIAS = OtherMod
const TOP_CONST = K.exported_symbol

function bare_generic end
function (::Type{BadSig}) end

abstract type AbstractSample end
struct TypedSample <: AbstractSample
    plain_field
    count::Int = default_global_fn()
    named::@NamedTuple{count::Int,basis::AllowedType}
    block_named::Base.@NamedTuple begin
        step::UInt64
        label::BlockType
    end
    curly_lit::NamedTuple{(:count, :basis),Tuple{Int,CurlyType}}
    curly_dyn::NamedTuple{DynNames,Tuple{Int}}
end

@enum ModeEnum::UInt8 begin
    MODE_A = 1
    MODE_B = 2
end

@enum ShortEnum SHORT_X SHORT_Y

function sample_worker(a::Int, K = 1; kw::Float32 = 0.0f0) where {T}
    local_x = K.shadowed_ref
    for item in (1, 2)
        local_x += item
    end
    while false
        break
    end
    ys = [item for item in (1, 2)]
    fn = (K, z) -> begin
        inner = K.lambda_shadowed + global_from_lambda
        return inner + z
    end
    map(ys) do elem
        return elem + global_from_do
    end
    inner_helper(v) = v + global_from_inner
    quoted = quote
        ignored_inside_quote
    end
    return fn(local_x, a) + inner_helper(a) + global_outer
end

short_def(x::Int) = K.short_ref + x
"""

const _SOURCE_AUDIT_CONST_FIELDS_SAMPLE = """
Base.@kwdef mutable struct ConstFieldFixture
    const foo::ConstFieldType
    const bare_const
    const defaulted_const::ConstDefaultType = default_const_fn()
    const bare_default_const = default_bare_const_fn()
    const same_named_const::ConstSameType = same_named_const()
    const nested_const::@NamedTuple{inner_field::ConstNamedTupleType}
    ConstFieldFixture(x) = new(x, inner_ctor_global())
end
function use_const_name(x)
    return foo(x)
end
"""

function _run_source_audit_in_process(argv::Vector{String})
    return mktempdir() do directory
        out_path = joinpath(directory, "stdout.tsv")
        saved_args = copy(ARGS)
        fixture = Module(gensym(:SourceAuditUnitFixture))
        try
            copy!(ARGS, argv)
            open(out_path, "w") do io
                redirect_stdout(io) do
                    Base.include(fixture, joinpath(@__DIR__, "..", "source_audit.jl"))
                end
            end
        finally
            copy!(ARGS, saved_args)
        end
        return read(out_path, String)
    end
end

function _parse_source_audit_rows(output::AbstractString)
    rows = Vector{Tuple{Int,String,Vector{String}}}()
    for raw in split(output, '\n'; keepempty = false)
        parts = split(raw, '\t')
        push!(rows, (parse(Int, parts[1]), String(parts[2]), String.(parts[3:end])))
    end
    return rows
end

function _audit_rows_for(rows, index::Int, category::String)
    return [row for row in rows if row[1] == index && row[2] == category]
end

function _audit_decoded_by_kind(rows, kind::String)
    return Set(
        String(base64decode(row[3][2])) for
        row in rows if row[2] == kind && length(row[3]) >= 2
    )
end

@testset "Should count code lines, function complexity, types, and syntax errors when source_audit runs in metrics mode" begin
    # Given: one well-formed Julia file with docstrings, imports, branches, nested lambdas/quotes, and one broken file
    rows = mktempdir() do directory
        sample = joinpath(directory, "sample.jl")
        broken = joinpath(directory, "broken.jl")
        write(sample, _SOURCE_AUDIT_METRICS_SAMPLE)
        write(broken, "function unclosed(x\n    return x\n")
        # When: source_audit.jl runs in default metrics mode over both files
        _parse_source_audit_rows(_run_source_audit_in_process([sample, broken]))
    end

    # Then: code lines exclude imports/docstrings/comments, complexity excludes nested lambda/quote, and broken syntax emits an error row
    code_row = only(_audit_rows_for(rows, 1, "code"))
    code_lines = parse.(Int, split(only(code_row[3]), ','))
    @test !(1 in code_lines)
    @test !(2 in code_lines)
    @test !(4 in code_lines)
    @test 5 in code_lines
    class_rows = _audit_rows_for(rows, 1, "class")
    @test length(class_rows) == 1
    @test String(base64decode(class_rows[1][3][4])) == "MetricBox"
    fn_rows = _audit_rows_for(rows, 1, "function")
    branchy_row =
        only(r for r in fn_rows if occursin("branchy", String(base64decode(r[3][4]))))
    @test parse(Int, branchy_row[3][3]) == 8
    @test !isempty(_audit_rows_for(rows, 1, "complete"))
    err_row = only(_audit_rows_for(rows, 2, "error"))
    err_msg = String(base64decode(only(err_row[3])))
    @test occursin("ParseError:", err_msg)
    @test occursin("Expected `)`", err_msg)
end

@testset "Should expose Enzyme as a package dependency when scanning the OpenBLAS import" begin
    # Given: the actual provider file used by the public CPU launcher and its quality gate.
    provider = joinpath(@__DIR__, "..", "bin", "cpu_blas_import.jl")
    # When: the parser reads that file without loading the package.
    rows =
        _parse_source_audit_rows(_run_source_audit_in_process(["--dependencies", provider]))
    # Then: Enzyme is named explicitly, not hidden inside a dynamic load.
    @test _audit_decoded_by_kind(rows, "import") == Set(["import Enzyme"])
    @test isempty(_audit_decoded_by_kind(rows, "unsupported"))
end

@testset "Should emit imports, definitions, references, aliases, enums, NamedTuples, and unsupported dynamic forms when source_audit runs with --dependencies" begin
    # Given: a synthetic Julia file exercising every dependency_visit syntax branch without evaluating it
    rows = mktempdir() do directory
        deps_file = joinpath(directory, "deps_sample.jl")
        write(deps_file, _SOURCE_AUDIT_DEPS_SAMPLE)
        # When: source_audit.jl executes with --dependencies on the synthetic source
        _parse_source_audit_rows(
            _run_source_audit_in_process(["--dependencies", deps_file]),
        )
    end

    # Then: imports, static/dynamic includes, aliases, shadowing, NamedTuple field filtering, enums, and iterations match exact contracts
    @test "using Base: abs" in _audit_decoded_by_kind(rows, "import")
    @test "static_child.jl" in _audit_decoded_by_kind(rows, "include")
    unsupported = _audit_decoded_by_kind(rows, "unsupported")
    @test issubset(
        (
            "dynamic include",
            "dynamic source loading",
            "dynamic macro source loading",
            "unknown function signature",
        ),
        unsupported,
    )
    @test "bare_generic" in _audit_decoded_by_kind(rows, "declaration")
    defs = _audit_decoded_by_kind(rows, "definition")
    @test issubset(
        (
            "TOP_CONST",
            "TypedSample",
            "ModeEnum",
            "MODE_A",
            "ShortEnum",
            "SHORT_X",
            "sample_worker",
            "short_def",
        ),
        defs,
    )
    refs = _audit_decoded_by_kind(rows, "reference")
    @test issubset(
        (
            "Kamerton.exported_symbol",
            "Kamerton.short_ref",
            "default_global_fn",
            "AbstractSample",
            "AllowedType",
            "BlockType",
            "CurlyType",
            "DynNames",
            "global_from_lambda",
            "global_from_do",
            "global_from_inner",
            "global_outer",
        ),
        refs,
    )
    for omitted in (
        "count",
        "basis",
        "step",
        "label",
        "plain_field",
        "ignored_inside_quote",
        "Kamerton.shadowed_ref",
        "Kamerton.lambda_shadowed",
    )
        @test !(omitted in refs)
    end
    @test issubset(
        ("for", "while", "comprehension", "generator"),
        _audit_decoded_by_kind(rows, "iteration"),
    )
    @test !isempty(_audit_rows_for(rows, 1, "complete"))
end

@testset "Should emit only type and default-RHS dependencies when mutable struct fields are marked const" begin
    # Given: a mutable struct with typed, untyped, defaulted, same-named, and @NamedTuple const fields plus a real global call
    rows = mktempdir() do directory
        const_file = joinpath(directory, "const_fields.jl")
        write(const_file, _SOURCE_AUDIT_CONST_FIELDS_SAMPLE)
        # When: source_audit.jl executes with --dependencies on the const-field fixture
        _parse_source_audit_rows(
            _run_source_audit_in_process(["--dependencies", const_file]),
        )
    end

    # Then: const field names never become references, while field types, default RHS calls, inner constructors, and real calls stay visible
    refs = [
        (parse(Int, row[3][1]), String(base64decode(row[3][2]))) for
        row in rows if row[2] == "reference" && length(row[3]) >= 2
    ]
    @test (2, "ConstFieldType") in refs
    @test (4, "ConstDefaultType") in refs
    @test (4, "default_const_fn") in refs
    @test (5, "default_bare_const_fn") in refs
    @test (6, "ConstSameType") in refs
    @test count(==((6, "same_named_const")), refs) == 1
    @test (7, "ConstNamedTupleType") in refs
    @test (8, "inner_ctor_global") in refs
    @test (11, "foo") in refs
    @test !((2, "foo") in refs)
    for omitted in (
        "bare_const",
        "defaulted_const",
        "bare_default_const",
        "nested_const",
        "inner_field",
    )
        @test !any(name == omitted for (_, name) in refs)
    end
    @test !isempty(_audit_rows_for(rows, 1, "complete"))
end
