isdefined(@__MODULE__, :reactant_canonical_lifecycle_request) ||
    include("../reactant/canonical/test_support.jl")
isdefined(@__MODULE__, :ordinary_trajectory_fixture) ||
    include("../reactant/ordinary/ordinary_trajectory_test_support.jl")
include("../reactant/ordinary/ordinary_trajectory_cli_test_support.jl")

@testset "Should refuse synthetic source context when a real ordinary trajectory is requested" begin
    # Given: a synthetic unit context, not an orchestration receipt.
    # When: the real source-bound consumer checks the current checkout.
    error = withenv(backward_source_environment()...) do
        captured_test_failure(ordinary_trajectory_source_binding)
    end
    # Then: no request, native child or vendor import starts under that identity.
    @test error isa RunnerError
    @test error.code == :snapshot_binding_failed
    @test occursin("differs from HEAD", error.message)
    missing = withenv(backward_source_environment("", "")...) do
        captured_test_failure(ordinary_trajectory_source_binding)
    end
    @test missing isa RunnerError
    @test missing.code == :snapshot_binding_failed
end

function ordinary_trajectory_coverage_path_controls(root, tracked)
    core = Kamerton
    tracked_output = tracked * ".123.cov"
    write(tracked_output, "# changed tracked coverage fixture\n")
    dirty = captured_test_failure(() -> ordinary_trajectory_source_binding(; root))
    @test dirty isa RunnerError
    @test occursin("consumed source is dirty", dirty.message)
    write(tracked_output, "# tracked source fixture\n")
    output_link = tracked * ".2895228.cov"
    symlink(tracked * ".2895227.cov", output_link)
    @test !ordinary_trajectory_generated_coverage(root, relpath(output_link, root))
    @test_throws RunnerError ordinary_trajectory_source_binding(; root)
    rm(output_link)
    source_link = joinpath(dirname(tracked), "alias.jl")
    symlink(tracked, source_link)
    write(source_link * ".2895227.cov", "# generated fixture\n")
    @test !ordinary_trajectory_generated_coverage(
        root,
        relpath(source_link * ".2895227.cov", root),
    )
    rm(source_link * ".2895227.cov")
    rm(source_link)
    @test !ordinary_trajectory_generated_coverage(
        root,
        core._RUNNER_SOURCE_ROOT * "/src/../ext/runner/fixture.jl.2892443.cov",
    )
    alias = joinpath(dirname(tracked), "linked-directory")
    symlink(joinpath(root, "src/julia/Kamerton/ext/runner"), alias)
    @test !ordinary_trajectory_generated_coverage(
        root,
        relpath(joinpath(alias, "fixture.jl.2892443.cov"), root),
    )
    rm(alias)
end

function ordinary_trajectory_coverage_source_controls(root, source, fact)
    core = Kamerton
    tracked = joinpath(root, "src/julia/Kamerton/src/fixture.jl")
    coverage = (
        "src/julia/Kamerton/src/fixture.jl.2895227.cov",
        "src/julia/Kamerton/test/reactant/ordinary/fixture.jl.2807646.cov",
        "src/julia/Kamerton/ext/runner/fixture.jl.2892443.cov",
    )
    for relative in coverage
        path = joinpath(root, relative)
        mkpath(dirname(path))
        write(path, "        - # generated coverage fixture\n")
    end
    # Git lists all three sidecars; the source binding excludes only recognized coverage output.
    unfiltered = captured_test_failure() do
        isempty(
            fact([
                "ls-files",
                "--others",
                "--exclude-standard",
                "--",
                core._RUNNER_SOURCE_ROOT,
                "spec",
            ]),
        ) || throw(
            core._runner_snapshot_error("ordinary trajectory consumed source is dirty"),
        )
    end
    @test unfiltered isa RunnerError
    @test occursin("consumed source is dirty", unfiltered.message)
    @test ordinary_trajectory_source_binding(; root) == source
    @test length(
        split(
            fact(["ls-files", "--others", "--exclude-standard", "--", "src/julia"]),
            '\n',
        ),
    ) == 3
    # Tracked source remains protected independently of untracked output ignores.
    write(tracked, "# changed tracked source fixture\n")
    dirty = captured_test_failure(() -> ordinary_trajectory_source_binding(; root))
    @test dirty isa RunnerError
    @test occursin("consumed source is dirty", dirty.message)
    write(tracked, "# tracked source fixture\n")
    for relative in (
        "src/julia/Kamerton/src/untracked.jl",
        "src/julia/Kamerton/src/fixture.jl.review.cov",
        "src/julia/Kamerton/src/fixture.jl.289x.cov",
        "src/julia/Kamerton/src/orphan.jl.2895227.cov",
        "spec/fixture.jl.2895227.cov",
    )
        path = joinpath(root, relative)
        mkpath(dirname(path))
        write(path, "# untracked source fixture\n")
        dirty = captured_test_failure(() -> ordinary_trajectory_source_binding(; root))
        @test dirty isa RunnerError
        @test occursin("consumed source is dirty", dirty.message)
        rm(path)
    end
    ordinary_trajectory_coverage_path_controls(root, tracked)
    # An unrelated package in this temporary checkout is outside the declared source root.
    unrelated = "src/julia/Sibling/src/untracked.jl"
    mkpath(dirname(joinpath(root, unrelated)))
    write(joinpath(root, unrelated), "# unrelated source fixture\n")
    @test fact(["ls-files", "--others", "--exclude-standard", "--", unrelated]) == unrelated
    @test ordinary_trajectory_source_binding(; root) == source
end

@testset "Should preserve real source checks when the staged Git host serves a closed PATH" begin
    # Given: a temporary real Git checkout and the existing local locator schema.
    core = Kamerton
    git = ordinary_trajectory_git(core._runner_repository_root())
    mktempdir() do root
        run(`$git -C $root init --quiet`)
        for relative in (
            "src/julia/Kamerton/src/fixture.jl",
            "src/julia/Kamerton/src/fixture.jl.123.cov",
            "src/julia/Kamerton/test/reactant/ordinary/fixture.jl",
            "src/julia/Kamerton/ext/runner/fixture.jl",
            "spec/fixture.jl",
        )
            tracked = joinpath(root, relative)
            mkpath(dirname(tracked))
            write(tracked, "# tracked source fixture\n")
        end
        ignore = joinpath(root, ".gitignore")
        generated_ignores =
            read(joinpath(core._runner_repository_root(), ".gitignore"), String)
        write(ignore, generated_ignores)
        run(`$git -C $root add .gitignore src spec`)
        run(
            `$git -C $root -c user.name=Fixture -c user.email=fixture.invalid commit --quiet --allow-empty -m fixture`,
        )
        fact(arguments) = strip(read(`$git -C $root $arguments`, String))
        source = (;
            commit = fact(["rev-parse", "HEAD"]),
            tree = fact(["rev-parse", "HEAD^{tree}"]),
        )
        locator = joinpath(root, "build/coverage/tmp/test-tools.json")
        mkpath(dirname(locator))
        write(
            locator,
            core._canonical_json(
                Dict(
                    "schema" => "kamerton.coverage-test-tools/v1",
                    "git_executable" => realpath(git),
                    "julia_executable" => realpath(first(Base.julia_cmd().exec)),
                    "node_executable" => realpath(git),
                    "rust" => ordinary_trajectory_fixture_rust_tools(
                        realpath(git),
                        realpath(root),
                    ),
                ),
            ),
        )
        # When: the original consumer has no PATH, but an actual matching source identity.
        withenv("PATH" => "", backward_source_environment(source.commit, source.tree)...) do
            # Then: real Git checks succeed, while a synthetic identity still fails admission.
            @test ordinary_trajectory_git(root) == realpath(git)
            @test ordinary_trajectory_source_binding(; root) == source
            ordinary_trajectory_coverage_source_controls(root, source, fact)
            mismatch = withenv(backward_source_environment()...) do
                captured_test_failure(() -> ordinary_trajectory_source_binding(; root))
            end
            @test mismatch isa RunnerError
            @test mismatch.code == :snapshot_binding_failed
            @test occursin("differs from HEAD", mismatch.message)
            rm(locator)
            missing = withenv(backward_source_environment("", "")...) do
                captured_test_failure(() -> ordinary_trajectory_source_binding(; root))
            end
            @test missing isa RunnerError
            @test occursin("consumed source tree", missing.message)
        end
    end
end

@testset "Should refuse malformed staged hosts when Git is absent from PATH [$id]" for id in
                                                                                       (
    "schema",
    "extra-field",
    "relative",
    "node-relative",
    "symlink",
    "unresolved",
    "nonexecutable",
    "locator-symlink",
    "rust-field",
    "rust-host",
    "rust-root",
    "rust-channel",
)
    # Given: one adjacent mutation of the existing local executable locator contract.
    core = Kamerton
    git = realpath(ordinary_trajectory_git(core._runner_repository_root()))
    mktempdir() do root
        locator = joinpath(root, "build/coverage/tmp/test-tools.json")
        mkpath(dirname(locator))
        tools = Dict{String,Any}(
            "schema" => "kamerton.coverage-test-tools/v1",
            "git_executable" => git,
        )
        if id == "schema"
            tools["schema"] = "wrong"
        elseif id == "extra-field"
            tools["extra"] = git
        elseif id == "relative"
            tools["git_executable"] = "git"
        elseif id == "node-relative"
            tools["node_executable"] = "node"
        elseif id == "symlink"
            tools["git_executable"] = joinpath(root, "git-link")
            symlink(git, tools["git_executable"])
        elseif id == "unresolved"
            tools["git_executable"] =
                dirname(git) * "/../" * basename(dirname(git)) * "/" * basename(git)
        elseif id == "nonexecutable"
            tools["git_executable"] = joinpath(root, "not-executable")
            write(tools["git_executable"], "fixture")
            chmod(tools["git_executable"], 0o600)
        elseif startswith(id, "rust-")
            tools["rust"] = ordinary_trajectory_mutated_rust_tools(git, root, id)
        end
        write(locator, core._canonical_json(tools))
        if id == "locator-symlink"
            target = locator * ".target"
            mv(locator, target)
            symlink(target, locator)
        end
        # When: the test consumer resolves the closed-PATH host without starting a child.
        failure = withenv("PATH" => "") do
            captured_test_failure(() -> ordinary_trajectory_git(root))
        end
        # Then: no PATH widening or forged source mismatch hides the malformed locator.
        @test failure isa RunnerError
        @test failure.code == :snapshot_binding_failed
        @test occursin("staged test tools", failure.message)
    end
end

@testset "Should authenticate filesystem transports when synthetic publications exercise the CLI reader" begin
    # Given: actual request/artifact helpers, but deliberately synthetic output bytes.
    core = Kamerton
    fixture = ordinary_trajectory_fixture("2a")
    incoming =
        Dict(name => fixture.initial[name] for name in ("parameters", "input", "target"))
    mktempdir() do base
        prepared = ordinary_trajectory_cli_prepare(
            base,
            fixture.configuration,
            "forward",
            "transport-only",
            incoming;
            roles = (("output", BACKWARD_TENSORPACK),),
        )
        # When: the existing filesystem writer publishes an explicitly non-numerical result.
        declaration = only(prepared.request.expected_outputs)
        output = RunnerArtifactPayload(declaration, UInt8[1, 2, 3])
        result = core._runner_operation_result(prepared.request, 0, (output,))
        core._runner_prepare_publication_root!(prepared.plan)
        core._runner_publish_process_outcome(
            prepared.plan,
            (; result, authority = nothing),
            core.FileSystemRunnerArtifactWriter(),
        )
        published = ordinary_trajectory_cli_read(prepared, 0)
        # Then: the real filesystem bytes/declared digests and report binding survive.
        @test published.outputs["output"].bytes == output.bytes
        @test published.report.reference.path ==
              prepared.request.output_directory * "/report.json"
        @test published.result.report_bytes == result.report_bytes
        @test all(
            input ->
                read(core._runner_resolve_path(base, input.path)) ==
                core._runner_bytes(incoming[input.name].bytes),
            prepared.request.inputs,
        )
        rocm_environment = synthetic_reactant_rocm_environment()
        command = withenv("ROCM_PATH" => rocm_environment["ROCM_PATH"]) do
            Base.invokelatest(
                reactant_child_command,
                prepared.arguments,
                reactant_request_backend(prepared.request),
            )
        end
        @test any(
            argument ->
                startswith(argument, "--project=") &&
                endswith(argument, "/environments/reactant"),
            command.exec,
        )
        @test occursin("reactant_ordinary_main", join(command.exec, " "))
        @test occursin(prepared.arguments[3], join(command.exec, " "))
        write(only(prepared.plan.output_destinations), UInt8[1, 2, 4])
        error = captured_test_failure(() -> ordinary_trajectory_cli_read(prepared, 0))
        @test error isa RunnerError
        @test error.code == :output_set_mismatch
        # The dispatcher reuses this exact bounded ingress after successful publication.
        @test core._authenticate_dispatch_inputs(
            prepared.request,
            core._runner_forward_read_inputs(prepared.request, fixture.configuration, base),
        ) isa Tuple
        @test_throws RunnerError ordinary_trajectory_cli_prepare(
            base,
            fixture.configuration,
            "forward",
            "transport-only",
            incoming;
            roles = (("output", BACKWARD_TENSORPACK),),
        )
        input = only(
            reference for reference in prepared.request.inputs if reference.name == "input"
        )
        path = core._runner_resolve_path(base, input.path)
        altered = read(path)
        altered[end] ⊻= 0x01
        write(path, altered)
        changed_input = captured_test_failure(
            () -> core._runner_forward_read_inputs(
                prepared.request,
                fixture.configuration,
                base,
            ),
        )
        @test changed_input isa RunnerError
        @test changed_input.code == :input_digest_mismatch
    end
end

@testset "Should stop report-first without native import when the actual ordinary entry rejects corrupted ingress" begin
    # Given: a valid real ordinary request with a subsequently corrupted input file.
    core = Kamerton
    fixture = ordinary_trajectory_fixture("2a")
    incoming =
        Dict(name => fixture.initial[name] for name in ("parameters", "input", "target"))
    mktempdir() do base
        prepared = ordinary_trajectory_cli_prepare(
            base,
            fixture.configuration,
            "forward",
            "bad-ingress",
            incoming;
            roles = (("output", BACKWARD_TENSORPACK), ("loss", BACKWARD_TENSORPACK)),
        )
        input = only(
            reference for reference in prepared.request.inputs if reference.name == "input"
        )
        bytes = read(core._runner_resolve_path(base, input.path))
        bytes[end] ⊻= 0x01
        write(core._runner_resolve_path(base, input.path), bytes)
        # When: the shipping entry runs its real admission, file ingress and publication path.
        original_project = Base.active_project()
        exit_code = try
            Base.set_active_project(
                joinpath(
                    core._runner_repository_root(),
                    core._RUNNER_SOURCE_ROOT,
                    "environments",
                    "reactant",
                    "Project.toml",
                ),
            )
            Base.invokelatest(reactant_ordinary_main, prepared.arguments)
        finally
            Base.set_active_project(original_project)
        end
        report_bytes = read(prepared.plan.report_destination)
        failed = RunnerExecutionResult(exit_code, report_bytes)
        core._authenticate_runner_result(prepared.request, failed, nothing)
        error =
            captured_test_failure(() -> ordinary_trajectory_cli_read(prepared, exit_code))
        # Then: original report survives, no following lifecycle products or vendor load.
        @test exit_code == 4
        @test Dict(Dict(core._parse_json(report_bytes).members)["error"].members)["reason_code"] ==
              "invalid_forward_artifact"
        @test error isa RunnerError
        @test error.code == :native_lifecycle_failed
        @test error.message == failed.report_bytes
        @test all(path -> !ispath(path), prepared.plan.output_destinations)
        @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
    end
end

@testset "Should refuse a foreign producer when the trajectory checks source fields [$verb]" for verb in
                                                                                                 (
    "forward",
    "backward-from-cache",
    "train-step",
)
    # Given: a synthetic host producer grammar fixture, not a real Reactant observation.
    core = Kamerton
    request, _ = reactant_canonical_lifecycle_request(
        ordinary_trajectory_fixture("2a").configuration,
        verb,
        "source-fields",
        Dict();
        roles = (("output", BACKWARD_TENSORPACK),),
    )
    source = (; commit = BACKWARD_SOURCE_COMMIT, tree = BACKWARD_SOURCE_TREE)
    locks = Dict("files" => Any[], "absence_reason" => "synthetic fixture")
    unregistered_error = captured_test_failure(
        () -> core._runner_producer_identity("synthetic-test", :host, source, locks),
    )
    @test unregistered_error isa RunnerError
    @test unregistered_error.code == :snapshot_binding_failed
    producer = core._runner_producer_identity(
        core._RUNNER_BACKWARD_FAMILY_ID,
        :host,
        source,
        locks,
    )
    report = core._canonical_json(
        Dict("provenance" =>
                Dict("snapshots" => [Dict("producer_identity" => producer)])),
    )
    # When: only the existing producer grammar and exact source fields are checked.
    @test ordinary_trajectory_authenticate_source(request, report, source) === nothing
    error = captured_test_failure(
        () -> ordinary_trajectory_authenticate_source(
            request,
            report,
            (; commit = source.tree, tree = source.commit),
        ),
    )
    # Then: a changed identity cannot become source-bound numerical evidence.
    @test error isa RunnerError
    @test error.code == :snapshot_binding_failed
    @test occursin("producer source binding differs", error.message)
end
