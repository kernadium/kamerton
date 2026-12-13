# Pinned native/CoverageTools line collector; no branch instrumentation or counts.
import Logging, StyledStrings
using Kamerton
using CoverageTools
using SHA

VERSION == v"1.13.4" || error("native coverage Julia version differs")
Base.pkgversion(CoverageTools) == v"1.4.2" || error("CoverageTools version differs")
get(ENV, "DISABLE_AMEND_COVERAGE_FROM_SRC", "no") == "no" ||
    error("source amendment cannot be disabled")
length(ARGS) == 1 || error("native_lcov.jl expects clean or the protected output path")
const COVERAGE_REPOSITORY_ROOT = normpath(joinpath(@__DIR__, "..", "..", ".."))
const COVERAGE_SOURCE_ROOTS =
    Tuple(joinpath(@__DIR__, name) for name in ("src", "ext", "bin"))
const COVERAGE_TEST_ROOTS = (joinpath(@__DIR__, "test"),)
const COVERAGE_ENTRY_FILES = Tuple(
    joinpath(@__DIR__, name) for name in
    ("quality.jl", "source_audit.jl", "reactant_deprecation_guard.jl", "native_lcov.jl")
)
const COVERAGE_WRITER_SHA256 = "b4c8bd9a5659b4a8c2ee9f2cc09e16313a131a820c94bae8164364f0e7da5d64"
writer = joinpath(dirname(pathof(CoverageTools)), "lcov.jl")
bytes2hex(SHA.sha256(read(writer))) == COVERAGE_WRITER_SHA256 ||
    error("pinned line-only writer source differs")

function validate_native_cov_sources()
    for root in (COVERAGE_SOURCE_ROOTS..., COVERAGE_TEST_ROOTS...)
        islink(root) && error(
            "native coverage source root is a symlink; coverage must measure owned source, not linked substitutes; restore the source directory (non-waivable)",
        )
        isdir(root) || error(
            "native coverage source root is missing; coverage requires the complete source denominator; restore the source directory, not an exclusion (non-waivable)",
        )
        for (directory, children, files) in walkdir(root; follow_symlinks = false)
            any(islink(joinpath(directory, name)) for name in (children..., files...)) &&
                error(
                    "native coverage source entry is a symlink; coverage must measure owned source, not linked substitutes; restore the regular source entry (non-waivable)",
                )
        end
    end
    return nothing
end

function native_cov_source_raw(source)
    # CoverageTools 1.4.2 process_cov uses substring matching (lines 189-194).
    # Recheck this supplier limitation at each CoverageTools upgrade.
    paths = filter(readdir(dirname(source); join = true)) do path
        occursin(source, path) && occursin(".cov", path)
    end
    for path in paths
        (
            CoverageTools.iscovfile(path) &&
            replace(path, r"\.?[0-9]*\.cov$" => "") == source
        ) || error(
            "ambiguous native coverage counter $path for source $source; CoverageTools 1.4.2 process_cov matches occursin(filename, file), so this lookalike could contaminate counts; rename or remove the lookalike before collecting (non-waivable)",
        )
    end
    return paths
end

function native_cov_raw_metadata(path)
    (!islink(path) && isfile(path) && stat(path).nlink == 1) || error(
        "native coverage raw counter is not a regular single-link file; cleanup must not follow substitutes; restore compiler-owned regular counters before collecting (non-waivable)",
    )
    metadata = stat(path)
    return (metadata.inode, metadata.size, metadata.mtime, metadata.ctime)
end

function native_cov_raw_files()
    validate_native_cov_sources()
    paths = String[]
    for root in (COVERAGE_SOURCE_ROOTS..., COVERAGE_TEST_ROOTS...)
        for (directory, _, files) in walkdir(root; follow_symlinks = false)
            for name in files
                source = joinpath(directory, name)
                if splitext(name)[2] == ".jl" && isfile(source)
                    append!(paths, native_cov_source_raw(source))
                end
            end
        end
    end
    for source in COVERAGE_ENTRY_FILES
        isfile(source) || continue
        append!(paths, native_cov_source_raw(source))
    end
    return Dict{String,Tuple{UInt64,Int64,Float64,Float64}}(
        path => native_cov_raw_metadata(path) for path in paths
    )
end

function clean_native_cov_raw(paths)
    # Revalidate the complete discovered set before deleting any exact target.
    current = native_cov_raw_files()
    all(pair -> get(current, first(pair), nothing) == last(pair), paths) || error(
        "native coverage raw counters changed; refusing to erase unpublished counts; inspect and stop concurrent counter writers before the normal collection lifecycle (non-waivable)",
    )
    foreach(rm, keys(paths))
    return nothing
end

function publish_native_lcov(output, files, raw_files)
    native_cov_raw_files() # Refuse newly appeared lookalikes before publication too.
    CoverageTools.LCOV.writefile(output, files)
    # Failed publication leaves the compiler-native counters available for diagnosis.
    clean_native_cov_raw(raw_files)
    return nothing
end

# Include every registered production file, even if the compiler maps no executable lines.
function native_coverage_records()
    files = CoverageTools.FileCoverage[]
    for root in COVERAGE_SOURCE_ROOTS
        append!(files, CoverageTools.process_folder(root))
    end
    for path in COVERAGE_ENTRY_FILES
        push!(files, CoverageTools.process_file(path, dirname(path)))
    end
    return files
end

if only(ARGS) == "clean"
    clean_native_cov_raw(native_cov_raw_files())
else
    relative = "build/coverage/julia/coverage.info"
    only(ARGS) == relative || error("native LCOV output path differs")
    output = joinpath(COVERAGE_REPOSITORY_ROOT, relative)
    (ispath(output) || islink(output)) && error("native LCOV output already exists")
    raw_files = native_cov_raw_files()
    files = native_coverage_records()
    # The compiler-native source amendment marks never-called bodies uncovered;
    # it does not derive branch hits. Files with zero executable lines remain records.
    portable = map(files) do file
        relative_path = relpath(file.filename, COVERAGE_REPOSITORY_ROOT)
        startswith(relative_path, "../") &&
            error("coverage source is outside repository")
        CoverageTools.FileCoverage(relative_path, file.source, file.coverage)
    end
    sort!(portable; by = file -> file.filename)
    mkpath(dirname(output))
    publish_native_lcov(output, portable, raw_files)
end
