# Orchestration supplies the identity; this test consumer checks the consumed checkout.
# This is not a new producer receipt or an engine registration.
function ordinary_trajectory_source_binding(; root = Kamerton._runner_repository_root())
    core = Kamerton
    source = core._runner_source_context()
    git = ordinary_trajectory_git(root)
    fact(arguments) = strip(read(Cmd(Cmd([git; arguments]); dir = root), String))
    source.commit == fact(["rev-parse", "HEAD"]) &&
    source.tree == fact(["rev-parse", "HEAD^{tree}"]) ||
        throw(core._runner_snapshot_error("ordinary trajectory source differs from HEAD"))
    roots = [core._RUNNER_SOURCE_ROOT, "spec"]
    untracked = Cmd(`$git ls-files --others --exclude-standard -z -- $roots`; dir = root)
    success(Cmd(Cmd([git, "diff", "--quiet", "HEAD", "--", roots...]); dir = root)) &&
    all(
        relative -> ordinary_trajectory_generated_coverage(root, relative),
        split(read(untracked, String), '\0'; keepempty = false),
    ) || throw(core._runner_snapshot_error("ordinary trajectory consumed source is dirty"))
    return source
end

# Same source-adjacent PID convention as native_lcov.jl, not a general .cov exclusion.
function ordinary_trajectory_generated_coverage(root, relative)
    startswith(relative, Kamerton._RUNNER_SOURCE_ROOT * "/") || return false
    any(part -> part in ("", ".", ".."), split(relative, '/')) && return false
    matched = match(r"^(.*\.jl)\.[0-9]+\.cov\z", basename(relative))
    matched === nothing && return false
    base = normpath(abspath(root))
    output = joinpath(base, relative)
    source = joinpath(dirname(output), matched.captures[1])
    return !islink(output) &&
           isfile(output) &&
           realpath(output) == output &&
           !islink(source) &&
           isfile(source) &&
           realpath(source) == source
end

# Reuse the ordinary local test-tools locator, never a source/evidence receipt.
function ordinary_trajectory_git(root)
    git = Sys.which("git")
    git === nothing || return git
    core = Kamerton
    tools = core._runner_snapshot_fact("staged test tools") do
        path = joinpath(root, "build/coverage/tmp/test-tools.json")
        !islink(path) && isfile(path) || throw(
            core._runner_snapshot_error("staged test tools locator is not regular"),
        )
        document = core._parse_json(read(path))
        document isa core._JsonObject || throw(
            core._runner_snapshot_error("staged test tools locator is not an object"),
        )
        Dict(document.members)
    end
    fields = Set(("schema", "git_executable"))
    issubset(fields, keys(tools)) &&
    issubset(keys(tools), union(fields, ("julia_executable", "node_executable", "rust"))) &&
    tools["schema"] == "kamerton.coverage-test-tools/v1" ||
        throw(core._runner_snapshot_error("staged test tools locator schema differs"))
    for name in setdiff(keys(tools), ("schema", "rust"))
        ordinary_trajectory_test_host(tools[name])
    end
    haskey(tools, "rust") && ordinary_trajectory_test_rust(tools["rust"])
    return tools["git_executable"]
end

function ordinary_trajectory_test_rust(value)
    fields = Set((
        "channel",
        "cargo_executable",
        "rustc_executable",
        "rustup_executable",
        "native_linker_executable",
        "native_ld_executable",
        "c_compiler_executable",
        "cargo_home",
        "rustup_home",
    ))
    value isa Kamerton._JsonObject ||
        throw(Kamerton._runner_snapshot_error("staged test tools Rust object differs"))
    tools = Dict(value.members)
    Set(keys(tools)) == fields &&
    all(item -> item isa String && !isempty(item), values(tools)) &&
    occursin(r"^[A-Za-z0-9_.-]+\z", tools["channel"]) ||
        throw(Kamerton._runner_snapshot_error("staged test tools Rust fields differ"))
    for name in setdiff(fields, ("channel", "cargo_home", "rustup_home"))
        ordinary_trajectory_test_host(tools[name])
    end
    for name in ("cargo_home", "rustup_home")
        ordinary_trajectory_test_root(tools[name])
    end
    return nothing
end

function ordinary_trajectory_test_root(path)
    isabspath(path) && !islink(path) && isdir(path) && realpath(path) == path ||
        throw(Kamerton._runner_snapshot_error("staged test tools Rust root differs"))
    return nothing
end

function ordinary_trajectory_fixture_rust_tools(host, root)
    # Local locator-shape fixture only; none of these hosts is invoked as Rust.
    tools = Dict(
        name => host for name in (
            "cargo_executable",
            "rustc_executable",
            "rustup_executable",
            "native_linker_executable",
            "native_ld_executable",
            "c_compiler_executable",
        )
    )
    merge!(
        tools,
        Dict("channel" => "TEST_ONLY_fixture", "cargo_home" => root, "rustup_home" => root),
    )
    return tools
end

function ordinary_trajectory_mutated_rust_tools(host, root, id)
    tools = ordinary_trajectory_fixture_rust_tools(host, realpath(root))
    if id == "rust-field"
        delete!(tools, "rustc_executable")
    elseif id == "rust-host"
        tools["cargo_executable"] = "cargo"
    elseif id == "rust-root"
        tools["cargo_home"] = joinpath(root, "linked-root")
        symlink(root, tools["cargo_home"])
    else
        tools["channel"] = "../other"
    end
    return tools
end

function ordinary_trajectory_test_host(path)
    path isa String &&
    isabspath(path) &&
    !islink(path) &&
    isfile(path) &&
    realpath(path) == path &&
    isexecutable(path) || throw(
        Kamerton._runner_snapshot_error(
            "staged test tools host is not a resolved executable",
        ),
    )
    return nothing
end

function ordinary_trajectory_authenticate_source(request, report_bytes, source)
    core = Kamerton
    request.verb in ("forward", "backward-from-cache", "train-step") || return nothing
    report = Dict(core._parse_json(report_bytes).members)
    provenance = Dict(report["provenance"].members)
    snapshots = provenance["snapshots"]
    length(snapshots) == 1 ||
        throw(core._runner_snapshot_error("ordinary graph report must retain its producer"))
    snapshot = Dict(only(snapshots).members)
    producer =
        Dict(core._runner_validate_snapshot_producer(snapshot["producer_identity"]).members)
    consumed = Dict(producer["source"].members)
    consumed["commit"] == source.commit && consumed["tree"] == source.tree ||
        throw(core._runner_snapshot_error("ordinary graph producer source binding differs"))
    return nothing
end
