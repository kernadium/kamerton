import Kamerton:
    FileSystemRunnerArtifactWriter,
    _AbstractRunnerFileOperations,
    _NativeRunnerFileOperations,
    _RunnerStagedArtifact,
    _runner_before_stage_authentication!,
    _runner_link_create_once!,
    _runner_remove_path!

mutable struct RunnerInjectedLinkFailure <: _AbstractRunnerFileOperations
    native::_NativeRunnerFileOperations
    failing_call::Int
    fail_after_link::Bool
    failure_hook::Function
    calls::Int
end

RunnerInjectedLinkFailure(
    failing_call;
    fail_after_link = false,
    failure_hook = (source, destination) -> nothing,
) = RunnerInjectedLinkFailure(
    _NativeRunnerFileOperations(),
    failing_call,
    fail_after_link,
    failure_hook,
    0,
)

function Kamerton._runner_link_create_once!(
    operations::RunnerInjectedLinkFailure,
    source::String,
    destination::String,
)
    operations.calls += 1
    failing = operations.calls == operations.failing_call
    if failing && !operations.fail_after_link
        operations.failure_hook(source, destination)
        error("injected create-once failure before link")
    end
    _runner_link_create_once!(operations.native, source, destination)
    if failing
        operations.failure_hook(source, destination)
        error("injected create-once failure after link")
    end
    return nothing
end

function Kamerton._runner_remove_path!(operations::RunnerInjectedLinkFailure, path::String)
    return _runner_remove_path!(operations.native, path)
end

mutable struct RunnerCompetingLink <: _AbstractRunnerFileOperations
    native::_NativeRunnerFileOperations
    competing_call::Int
    calls::Int
end

RunnerCompetingLink(competing_call) =
    RunnerCompetingLink(_NativeRunnerFileOperations(), competing_call, 0)

function Kamerton._runner_link_create_once!(
    operations::RunnerCompetingLink,
    source::String,
    destination::String,
)
    operations.calls += 1
    if operations.calls == operations.competing_call
        write(destination, "competing-bytes")
    end
    return _runner_link_create_once!(operations.native, source, destination)
end

function Kamerton._runner_remove_path!(operations::RunnerCompetingLink, path::String)
    return _runner_remove_path!(operations.native, path)
end

mutable struct RunnerStageIdentityAttack <: _AbstractRunnerFileOperations
    native::_NativeRunnerFileOperations
    attack::Symbol
    staging_path::Union{Nothing,String}
end

RunnerStageIdentityAttack(attack::Symbol) =
    RunnerStageIdentityAttack(_NativeRunnerFileOperations(), attack, nothing)

function Kamerton._runner_before_stage_authentication!(
    operations::RunnerStageIdentityAttack,
    artifact::_RunnerStagedArtifact,
)
    operations.staging_path = artifact.staging_path
    if operations.attack === :replace
        rm(artifact.staging_path)
        write(artifact.staging_path, UInt8[0x01, 0x02])
    elseif operations.attack === :mutate
        write(artifact.staging_path, UInt8[0x09, 0x08])
    else
        error("unknown staged-identity test attack")
    end
    return nothing
end

function Kamerton._runner_link_create_once!(
    operations::RunnerStageIdentityAttack,
    source::String,
    destination::String,
)
    return _runner_link_create_once!(operations.native, source, destination)
end

function Kamerton._runner_remove_path!(operations::RunnerStageIdentityAttack, path::String)
    return _runner_remove_path!(operations.native, path)
end

function runner_file_system_writes(root)
    return (
        RunnerArtifactWrite(joinpath(root, "first.bin"), UInt8[0x01, 0x02], false),
        RunnerArtifactWrite(joinpath(root, "second.bin"), UInt8[0x03], false),
        RunnerArtifactWrite(
            joinpath(root, "report.json"),
            codeunits("{\"status\":\"success\"}"),
            true,
        ),
    )
end

@testset "Should publish exact filesystem bytes when the complete artifact set commits" begin
    # Given: a valid runner result and one fresh filesystem output directory
    mktempdir() do request_directory
        output_directory = joinpath(request_directory, "out")
        mkdir(output_directory)
        first = declaration("first", "out/first.bin")
        second = declaration("second", "out/second.bin")
        request = make_request(
            request_id = "filesystem-publication",
            verb = "forward",
            expected_outputs = (first, second),
        )
        outputs = (
            RunnerArtifactPayload(first, UInt8[0x01, 0x02]),
            RunnerArtifactPayload(second, UInt8[0x03]),
        )
        result = result_for_request(
            TestExecutor(outputs = Dict("filesystem-publication" => outputs)),
            request,
        )
        plan = RunnerPublicationPlan(
            request;
            request_directory = request_directory,
            report_destination = "out/report.json",
        )
        writer = FileSystemRunnerArtifactWriter()

        # When: the runner publishes through its native create-once implementation
        receipt = publish_artifacts(
            plan,
            result,
            writer;
            capability_authority = test_capability_authority(request.requested_execution),
        )

        # Then: outputs are exact, the report is last, receipts authenticate, and stages are absent
        @test read(plan.output_destinations[1]) == UInt8[0x01, 0x02]
        @test read(plan.output_destinations[2]) == UInt8[0x03]
        @test read(plan.report_destination, String) == result.report_bytes
        @test map(row -> row.destination, receipt.artifacts) ==
              (plan.output_destinations..., plan.report_destination)
        @test all(row -> artifact_exists(writer, row.destination), receipt.artifacts)
        @test sort(readdir(output_directory)) == ["first.bin", "report.json", "second.bin"]
    end
end

@testset "Should preserve an occupied destination when the filesystem set preflight refuses" begin
    # Given: a complete write set whose second destination contains older bytes
    mktempdir() do root
        writes = runner_file_system_writes(root)
        write(writes[2].destination, "older-bytes")
        writer = FileSystemRunnerArtifactWriter()

        # When: the concrete writer preflights every destination after verified staging
        error = captured_test_failure() do
            publish_create_once!(writer, root, writes)
        end

        # Then: no new artifact is visible and the occupied bytes are unchanged
        @test error isa RunnerError
        @test error.code == :output_commit_failed
        @test fieldnames(RunnerError) == (:code, :message)
        @test !occursin("Manual recovery required", error.message)
        @test !ispath(writes[1].destination)
        @test read(writes[2].destination, String) == "older-bytes"
        @test !ispath(writes[3].destination)
        @test readdir(root) == ["second.bin"]
    end
end

for attack in (:mutate, :replace)
    @testset "Should preserve a staged file when its authenticated identity changes [$attack]" begin
        # Given: an exact stage changed before its independent byte-identity authentication
        mktempdir() do root
            writes = runner_file_system_writes(root)
            operations = RunnerStageIdentityAttack(attack)

            # When: the concrete writer authenticates the completed staged file
            error = captured_test_failure() do
                publish_create_once!(FileSystemRunnerArtifactWriter(operations), root, writes)
            end

            # Then: the changed stage survives and its private locator is disclosed for recovery
            @test error isa RunnerError
            @test operations.staging_path isa String
            staged_path = operations.staging_path::String
            @test occursin(
                "Manual recovery required for paths: $staged_path",
                error.message,
            )
            expected_bytes = attack === :mutate ? UInt8[0x09, 0x08] : UInt8[0x01, 0x02]
            @test read(staged_path) == expected_bytes
            @test !ispath(writes[1].destination)
            @test !ispath(writes[2].destination)
            @test !ispath(writes[3].destination)
        end
    end
end

@testset "Should reject a symbolic-link parent when filesystem artifacts are staged" begin
    # Given: a lexical child of the output root whose parent is a symbolic link
    mktempdir() do root
        real_parent = mktempdir()
        try
            linked_parent = joinpath(root, "linked")
            symlink(real_parent, linked_parent)
            writes = (
                RunnerArtifactWrite(
                    joinpath(linked_parent, "value.bin"),
                    UInt8[0x01],
                    false,
                ),
                RunnerArtifactWrite(joinpath(root, "report.json"), UInt8[0x02], true),
            )

            # When: the concrete writer rechecks the physical parent path
            error = captured_test_failure() do
                publish_create_once!(FileSystemRunnerArtifactWriter(), root, writes)
            end

            # Then: the linked route refuses before bytes reach either physical directory
            @test error isa RunnerError
            @test error.code == :output_commit_failed
            @test !ispath(joinpath(real_parent, "value.bin"))
            @test !ispath(writes[2].destination)
        finally
            rm(real_parent; recursive = true)
        end
    end
end

for fail_after_link in (false, true)
    @testset "Should roll back linked outputs when a later publication fails after=$fail_after_link" begin
        # Given: a writer that fails on the second create-once call before or after its effect
        mktempdir() do root
            writes = runner_file_system_writes(root)
            operations = RunnerInjectedLinkFailure(2; fail_after_link = fail_after_link)
            writer = FileSystemRunnerArtifactWriter(operations)

            # When: the complete staged set reaches the injected later failure
            error = captured_test_failure() do
                publish_create_once!(writer, root, writes)
            end

            # Then: every transaction-owned publication is removed and retry names remain fresh
            expected_recovered =
                fail_after_link ? (writes[1].destination, writes[2].destination) :
                (writes[1].destination,)
            @test error isa RunnerError
            @test error.code == :output_commit_failed
            @test occursin(
                "Recovered published paths: $(join(expected_recovered, ", "))",
                error.message,
            )
            @test !occursin("Manual recovery required", error.message)
            @test isempty(readdir(root))
        end
    end
end

@testset "Should preserve a competing create-once winner when a filesystem race is lost" begin
    # Given: another writer that occupies the second destination at the exact link boundary
    mktempdir() do root
        writes = runner_file_system_writes(root)
        writer = FileSystemRunnerArtifactWriter(RunnerCompetingLink(2))

        # When: the native hard-link primitive refuses to overwrite the competing entry
        error = captured_test_failure() do
            publish_create_once!(writer, root, writes)
        end

        # Then: the first publication is rolled back and foreign bytes are never removed
        @test error isa RunnerError
        @test occursin("Recovered published paths: $(writes[1].destination)", error.message)
        @test !occursin("Manual recovery required", error.message)
        @test !ispath(writes[1].destination)
        @test read(writes[2].destination, String) == "competing-bytes"
        @test !ispath(writes[3].destination)
        @test readdir(root) == ["second.bin"]
    end
end

@testset "Should name a changed published output when rollback cannot authenticate ownership" begin
    # Given: a later link failure that replaces the already-published first output with foreign bytes
    mktempdir() do root
        writes = runner_file_system_writes(root)
        replace_first = function (source, destination)
            rm(writes[1].destination)
            write(writes[1].destination, "foreign-output")
            return nothing
        end
        operations = RunnerInjectedLinkFailure(2; failure_hook = replace_first)

        # When: rollback reaches a path that no longer has the transaction-owned identity
        error = captured_test_failure() do
            publish_create_once!(FileSystemRunnerArtifactWriter(operations), root, writes)
        end

        # Then: the foreign evidence survives and its exact locator requires manual recovery
        @test error isa RunnerError
        @test !occursin("Recovered published paths", error.message)
        @test occursin(
            "Manual recovery required for paths: $(writes[1].destination)",
            error.message,
        )
        @test read(writes[1].destination, String) == "foreign-output"
        @test !ispath(writes[2].destination)
        @test !ispath(writes[3].destination)
    end
end

@testset "Should preserve referenced outputs when report-marker cleanup needs manual recovery" begin
    # Given: a report link that takes effect and is then replaced before a late failure surfaces
    mktempdir() do root
        writes = runner_file_system_writes(root)
        replace_report = function (source, destination)
            rm(destination)
            write(destination, "foreign-report")
            return nothing
        end
        operations = RunnerInjectedLinkFailure(
            3;
            fail_after_link = true,
            failure_hook = replace_report,
        )

        # When: recovery cannot authenticate and remove the visible report marker
        error = captured_test_failure() do
            publish_create_once!(FileSystemRunnerArtifactWriter(operations), root, writes)
        end

        # Then: report and referenced outputs remain together for coordinated manual recovery
        @test error isa RunnerError
        @test !occursin("Recovered published paths", error.message)
        @test occursin(
            "Manual recovery required for paths: $(join((
                writes[3].destination,
                writes[1].destination,
                writes[2].destination,
            ), ", "))",
            error.message,
        )
        @test read(writes[1].destination) == UInt8[0x01, 0x02]
        @test read(writes[2].destination) == UInt8[0x03]
        @test read(writes[3].destination, String) == "foreign-report"
    end
end
