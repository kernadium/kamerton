@testset "Should isolate the protocol pipe when managed and native libraries write stdout" begin
    # Given: a fresh real process using the same family descriptor wrapper as both engines.
    script = """
        import Logging, StyledStrings
        using Kamerton
        Kamerton._runner_session_process() do input, output
            println("managed library output")
            ccall(:puts, Cint, (Cstring,), "native library output")
            Kamerton._runner_session_write_frame(output, Dict("kind" => "empty", "sequence" => 1))
        end
        """
    project = dirname(Base.active_project()::String)
    command = `$(Base.julia_cmd()) --startup-file=no --project=$project -e $script`
    # When: both Julia and native stdio emit noise before the framed acknowledgement.
    process = captured_test_process(command)
    bytes = IOBuffer(process.stdout)
    diagnostics = String(process.stderr)
    # Then: stdout contains exactly one protocol frame; both noise sources reach stderr.
    @test process.exit_code == 0
    @test Kamerton._runner_session_read_frame(bytes) ==
          Kamerton._canonical_json(Dict("kind" => "empty", "sequence" => 1))
    @test eof(bytes)
    @test occursin("managed library output", diagnostics)
    @test occursin("native library output", diagnostics)
end

@testset "Should keep OPEN bounds specific to verb=$verb cyclic=$cyclic when allowance=$limit" for (
    verb,
    cyclic,
    limit,
    accepted,
) in (
    ("forward", false, 2147483647, true),
    ("forward", false, 2147483648, false),
    ("forward", false, 0, false),
    ("forward", false, true, false),
    ("train", false, 4096, true),
    ("train", false, 4097, false),
    ("train", true, 2147483647, true),
    ("train", true, 2147483648, false),
)
    # Given: one fixed-size ordinary request, independent of its declared session allowance.
    inputs =
        cyclic ?
        (
            RunnerArtifactReference(
                "train_sequence_control",
                "kamerton:engine_protocol:1.0",
                "application/json",
                "train_sequence_control.json",
                UInt64(64),
                repeat("c", 64),
            ),
        ) : ()
    document = Dict{String,Any}(
        "kind" => "open",
        "request" => RunnerTestSupport.request_document(; verb, inputs),
        "sequence" => 0,
        "session_id" => repeat("a", 32),
        "session_work_limit" => limit,
    )
    bytes = Kamerton._canonical_json(document)
    # When: framing admission decodes the upper bound without constructing any work sequence.
    # Then: forward and cyclic train allow up to 2^31-1; non-cyclic train stays capped at 4096.
    if accepted
        opening = Kamerton._runner_session_open(bytes)
        @test opening.limit == limit && opening.request.verb == verb
    else
        @test_throws RunnerError Kamerton._runner_session_open(bytes)
    end
end

@testset "Should invoke a loaded callback when its native extension world is newer than the session loop" begin
    # Given: callbacks defined after the shared loop, as a lazy extension does during OPEN.
    context = Module(gensym(:LateSessionCallbacks))
    Core.eval(context, quote
        function operation(counter)
            function run(count)
                counter[] += count
                return counter[]
            end
            function finish()
                return counter[]
            end
            return (; allows_positive_prefix = true, run, finish)
        end
    end)
    counter = Ref(0)
    operation = Base.invokelatest(getfield(context, :operation), counter)
    opening = (; nonce = repeat("a", 32), limit = 1, request = (; verb = "forward"))
    input = runner_session_test_stream(
        runner_session_test_command("run", 1; work_count = 1),
        runner_session_test_command("finish", 2),
    )
    # When: the pre-existing shared loop invokes the newly loaded owner's real callbacks.
    terminal = Kamerton._runner_session_commands(input, IOBuffer(), opening, operation)
    # Then: no world-age fallback, reload, or skipped computation is needed.
    @test terminal.completed == terminal.result == counter[] == 1
end

@testset "Should admit only the exact session argv grammar when a pipe service is selected [$case_id]" for (
    case_id,
    arguments,
    accepted,
) in (
    ("forward", ["forward", "--session", "--report", "out/report.json"], true),
    ("train", ["train", "--session", "--report", "out/report.json"], true),
    ("missing-report", ["forward", "--session"], false),
    ("wrong-verb", ["init", "--session", "--report", "out/report.json"], false),
    ("wrong-flag", ["train", "--session", "--request", "request.json"], false),
)
    # Given: an accepted ordinary session invocation or one adjacent argv mutation.
    # When: shared admission runs before either engine reads its first framed byte.
    # Then: malformed argv is usage, not EOF, and valid grammar performs no I/O.
    if accepted
        @test Kamerton._runner_session_arguments(arguments) === nothing
    else
        @test_throws RunnerError Kamerton._runner_session_arguments(arguments)
    end
end

@testset "Should retain live input when a controller sends its next frame after READY" begin
    # Given: the real descriptor wrapper with a controller that waits for its first reply.
    script = """
        import Logging, StyledStrings
        using Kamerton
        Kamerton._runner_session_process() do input, output
            Kamerton._runner_session_write_frame(output, Dict("kind" => "ready"))
            bytes = Kamerton._runner_session_read_frame(input)
            Kamerton._runner_session_write_bytes(output, bytes)
            eof(input) || error("controller did not half-close")
        end
        """
    project = dirname(Base.active_project()::String)
    child =
        open(`$(Base.julia_cmd()) --startup-file=no --project=$project -e $script`, "r+")
    ready = nothing
    echoed = nothing
    command = runner_session_test_command("empty", 1)
    try
        # When: the controller reads READY, then writes a new frame and half-closes ingress.
        ready = Kamerton._runner_session_read_frame(child)
        Kamerton._runner_session_write_frame(child, command)
        close(child.in)
        echoed = Kamerton._runner_session_read_frame(child)
        wait(child)
    finally
        close(child)
        process_running(child) && kill(child)
        wait(child)
    end
    # Then: the captured pipe waits for later data instead of treating a nonblocking read as EOF.
    @test child.exitcode == 0
    @test ready == Kamerton._canonical_json(Dict("kind" => "ready"))
    @test echoed == Kamerton._canonical_json(command)
end

@testset "Should preserve canonical control bytes when a framed round trip completes" begin
    # Given: an ordinary EMPTY command with no mathematical work.
    value = runner_session_test_command("empty", 1)
    # When: the shared family codec writes and reads its exact four-byte length frame.
    stream = runner_session_test_stream(value)
    bytes = Kamerton._runner_session_read_frame(stream)
    # Then: only the canonical payload is returned and the frame is fully consumed.
    @test bytes == Kamerton._canonical_json(value)
    @test eof(stream)
end

@testset "Should reject framed transport when its bounded bytes are invalid [$case_id]" for (
    case_id,
    bytes,
) in (
    ("missing-prefix", UInt8[]),
    ("short-prefix", UInt8[0, 0, 1]),
    ("zero-length", UInt8[0, 0, 0, 0]),
    ("oversized-length", UInt8[0xff, 0xff, 0xff, 0xff]),
    ("truncated-payload", UInt8[0, 0, 0, 2, 0x7b]),
)
    # Given: one adjacent invalid framing boundary.
    stream = IOBuffer(bytes)
    # When: the family codec reads it before any engine owner is constructed.
    # Then: the transport fails as artifact I/O, never as an acknowledged completion.
    failure = try
        Kamerton._runner_session_read_frame(stream)
        nothing
    catch error
        error
    end
    @test failure isa RunnerError
    @test failure.code === :input_digest_mismatch
end

@testset "Should reject a control when its closed schema or work allowance differs [$case_id]" for (
    case_id,
    value,
    sequence,
    remaining,
) in (
    ("replayed-sequence", runner_session_test_command("empty", 1), 2, 3),
    ("boolean-sequence", runner_session_test_command("empty", true), 1, 3),
    ("unknown-kind", runner_session_test_command("restart", 1), 1, 3),
    ("extra-field", runner_session_test_command("empty", 1; extra = 0), 1, 3),
    ("zero-work", runner_session_test_command("run", 1; work_count = 0), 1, 3),
    ("over-count", runner_session_test_command("run", 1; work_count = 4), 1, 3),
    ("finish-extra-field", runner_session_test_command("finish", 1; extra = 0), 1, 3),
)
    # Given: one invalid control at an otherwise valid sequence position.
    bytes = Kamerton._canonical_json(value)
    # When: the shared sequencer checks it against the immutable remaining allowance.
    # Then: no numerical callback can run for that command.
    @test_throws RunnerError Kamerton._runner_session_command(bytes, sequence, remaining)
end

@testset "Should acknowledge actual prefixes when EMPTY RUN and terminal FINISH are ordered" begin
    # Given: a callback with an explicit counter and one complete three-step allowance.
    opening = (; nonce = repeat("a", 32), limit = 3, request = (; verb = "forward"))
    completed = Ref(0)
    publications = Ref(0)
    operation = (
        allows_positive_prefix = true,
        run = count -> (completed[] += count),
        finish = () -> (publications[] += 1),
    )
    input = runner_session_test_stream(
        runner_session_test_command("empty", 1),
        runner_session_test_command("run", 2; work_count = 1),
        runner_session_test_command("run", 3; work_count = 2),
        runner_session_test_command("finish", 4),
    )
    output = IOBuffer()
    # When: all commands finish and FINISH observes the controller's EOF.
    terminal = Kamerton._runner_session_commands(input, output, opening, operation)
    seekstart(output)
    responses = [
        Dict(
            Kamerton._runner_session_object(Kamerton._runner_session_read_frame(output)).members,
        ) for _ = 1:3
    ]
    # Then: EMPTY did no work, each ACK names actual totals, and publication ran once.
    @test [response["kind"] for response in responses] == ["empty", "completed", "completed"]
    @test responses[2]["completed_total_work"] == 1
    @test responses[3]["completed_total_work"] == 3
    @test terminal.sequence == 4 && terminal.completed == completed[] == 3
    @test publications[] == 1 && eof(output)
end

@testset "Should finish only the permitted actual prefix when verb=$verb positive_prefix=$allows_positive_prefix and maximum=$limit" for (
    verb,
    allows_positive_prefix,
    limit,
    accepted,
) in (
    ("forward", true, 7, true),
    ("forward", true, 2147483647, true),
    ("train", false, 3, true),
    ("train", false, 7, false),
    ("train", true, 7, true),
    ("train", true, 2147483647, true),
)
    # Given: two completed RUNs and a declared allowance larger than their actual work.
    opening = (; nonce = repeat("a", 32), limit, request = (; verb))
    completed, publications = Ref(0), Ref(0)
    operation = (
        allows_positive_prefix = allows_positive_prefix,
        run = count -> (completed[] += count),
        finish = () -> (publications[] += 1; completed[]),
    )
    input = runner_session_test_stream(
        runner_session_test_command("run", 1; work_count = 1),
        runner_session_test_command("run", 2; work_count = 2),
        runner_session_test_command("finish", 3),
    )
    output = IOBuffer()
    # When: FINISH follows a complete positive prefix, not the entire declared maximum.
    # Then: forward and cyclic train publish actual work once; non-cyclic train still requires exact limit.
    if accepted
        terminal = Kamerton._runner_session_commands(input, output, opening, operation)
        @test terminal.completed == terminal.result == completed[] == 3
        @test publications[] == 1
    else
        @test_throws RunnerError Kamerton._runner_session_commands(
            input,
            output,
            opening,
            operation,
        )
        @test publications[] == 0
    end
    seekstart(output)
    responses = [
        Dict(
            Kamerton._runner_session_object(Kamerton._runner_session_read_frame(output)).members,
        ) for _ = 1:2
    ]
    @test [response["completed_total_work"] for response in responses] == [1, 3]
    @test completed[] == 3 && eof(output)
end

@testset "Should withhold terminal publication when the session fails [$case_id]" for (
    case_id,
    limit,
    values,
    actual,
) in (
    ("input-eof", 1, (), 1),
    ("zero-finish", 1, (runner_session_test_command("finish", 1),), 0),
    (
        "overrun-after-prefix",
        1,
        (
            runner_session_test_command("run", 1; work_count = 1),
            runner_session_test_command("run", 2; work_count = 1),
            runner_session_test_command("finish", 3),
        ),
        1,
    ),
    (
        "trailing-after-finish",
        1,
        (
            runner_session_test_command("run", 1; work_count = 1),
            runner_session_test_command("finish", 2),
            runner_session_test_command("empty", 3),
        ),
        1,
    ),
    (
        "partial-trailing-after-finish",
        3,
        (
            runner_session_test_command("run", 1; work_count = 1),
            runner_session_test_command("finish", 2),
            runner_session_test_command("empty", 3),
        ),
        1,
    ),
    (
        "short-completion",
        1,
        (
            runner_session_test_command("run", 1; work_count = 1),
            runner_session_test_command("finish", 2),
        ),
        0,
    ),
    ("extra-completion", 1, (runner_session_test_command("run", 1; work_count = 1),), 2),
)
    # Given: a session with one missing, trailing, excess, or falsely completed control.
    opening = (; nonce = repeat("b", 32), limit, request = (; verb = "forward"))
    publications = Ref(0)
    operation = (
        allows_positive_prefix = true,
        run = _ -> actual,
        finish = () -> (publications[] += 1),
    )
    input = runner_session_test_stream(values...)
    # When: the actual shared loop encounters the failed boundary.
    # Then: no terminal callback publishes success or the incomplete state.
    @test_throws RunnerError Kamerton._runner_session_commands(
        input,
        IOBuffer(),
        opening,
        operation,
    )
    @test publications[] == 0
end

@testset "Should refuse cyclic train roles when distinct pair count exceeds 2045" begin
    # Given: a synthetic cyclic train role list with 2046 distinct (input, target) pairs.
    pack = ("kamerton:tensorpack:1.0", "application/vnd.kamerton.tensorpack.v1")
    json_id = ("kamerton:engine_protocol:1.0", "application/json")
    refs = RunnerArtifactReference[
        RunnerArtifactReference(
            name,
            identity[1],
            identity[2],
            "$name.bin",
            UInt64(16),
            repeat("a", 64),
        ) for (name, identity) in Kamerton._RUNNER_TRAIN_INPUTS
    ]
    push!(
        refs,
        RunnerArtifactReference(
            "train_sequence_control",
            json_id[1],
            json_id[2],
            "train_sequence_control.json",
            UInt64(64),
            repeat("b", 64),
        ),
    )
    for index = 0:2045
        ordinal = lpad(string(index), 8, '0')
        digest = lpad(string(index; base = 16), 64, '0')
        push!(
            refs,
            RunnerArtifactReference(
                "step_$(ordinal)_input",
                pack[1],
                pack[2],
                "s$(ordinal)i.tp",
                UInt64(16),
                digest,
            ),
        )
        push!(
            refs,
            RunnerArtifactReference(
                "step_$(ordinal)_target",
                pack[1],
                pack[2],
                "s$(ordinal)t.tp",
                UInt64(16),
                digest,
            ),
        )
    end
    # When: session role validation checks the cyclic distinct-pair bound.
    failure = try
        Kamerton._runner_train_roles(refs; session = true)
        nothing
    catch error
        error
    end
    # Then: K=2046 fails closed with its exact resource-bound message before any file I/O.
    @test failure isa ConfigurationError
    @test occursin(
        "cyclic train distinct-pair count is outside its 1..2045 resource bound",
        failure.message,
    )
end
