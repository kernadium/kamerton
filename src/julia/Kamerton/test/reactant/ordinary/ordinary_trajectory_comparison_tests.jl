# The full-size run-twice repeatability check of the Reactant graphics-card route, the tolerance
# judgement of every step against the canonical reference, and the hand-over of training state
# between engine processes, with a neuron reset between steps 2 and 3. Each roster runs its
# four-apply scenario twice, and the two runs must publish identical bytes. The two runs of a
# scenario always use different processes, so the comparison covers two separate compiles.
#
# A fresh engine process per request costs a full engine start-up, so only the
# first run of a roster that hands over a kind of state no other roster hands over runs in fresh
# processes; that roster's second run uses one engine process, this one. Every other roster runs
# once in this process and once in a child process that runs the whole scenario in one engine
# process. The run-twice comparison then also checks that a fresh-process hand-over and a
# one-process run agree. Kinds handed over in fresh processes
# (ORDINARY_TRAJECTORY_FRESH_PROCESS_ROSTERS):
#   2a: AdamW32 moments, a mean-squared-error activation cache, an interior block, no output bias;
#   3: hybrid q8 moment codes and scales, a cross-entropy activation cache, an output bias.
# 2b (AdamW32 moments, cross entropy, an output bias) hands over no kind that 2a or 3 does not.
if REACTANT_OPTIMIZER_TEST_BACKEND == "rocm"
    isdefined(@__MODULE__, :ordinary_trajectory_fixture) ||
        include("ordinary_trajectory_test_support.jl")
    isdefined(@__MODULE__, :ordinary_graph_publication_transports) ||
        include("ordinary_trajectory_comparison_test_support.jl")
    isdefined(@__MODULE__, :ordinary_trajectory_cli_context) ||
        include("ordinary_trajectory_cli_test_support.jl")

    const ORDINARY_TRAJECTORY_FRESH_PROCESS_ROSTERS = ("2a", "3")

    @testset "Should retain chronological own state when ordinary SCEN trajectories are independently judged [$roster]" for roster in
                                                                                                                            (
        "2a",
        "2b",
        "3",
    )
        # Given: only the authenticated initial state and SCEN request-local selectors.
        fixture = ordinary_trajectory_fixture(roster)
        # When: one complete own-state sequence runs twice before the existing external judges,
        # first in fresh engine processes where this roster owns a kind of handed-over state.
        # The second run never shares a process with the first.
        fresh = roster in ORDINARY_TRAJECTORY_FRESH_PROCESS_ROSTERS
        identity = "chronological-" * roster
        first = ordinary_source_bound_trajectory(fixture, identity; in_process = !fresh)
        first_words = ordinary_trajectory_repeat_words(first)
        repeated = if fresh
            run = ordinary_source_bound_trajectory(fixture, identity; in_process = true)
            (;
                words = ordinary_trajectory_repeat_words(run),
                run.processes,
                run.artifact_directory,
            )
        else
            child = ordinary_child_process_trajectory(
                roster,
                identity,
                REACTANT_OPTIMIZER_TEST_BACKEND,
            )
            (; child.words, child.processes, artifact_directory = "child process")
        end
        transports = ordinary_trajectory_transports(first, roster)
        graph = calibrated_graph_judge(transports.graph)
        optimizer = calibrated_optimizer_judge(transports.optimizer)
        # Then: repeat/lineage holds and each missing accuracy control remains NoEvidence.
        @test first_words == repeated.words
        @test ordinary_trajectory_separate_processes(first.processes, repeated.processes)
        # Negative control: the process check fires when both runs report the same processes.
        @test !ordinary_trajectory_separate_processes(first.processes, first.processes)
        @test length(graph) == 8
        @test length(optimizer) == 4
        for result in graph
            assert_calibrated_comparison_pass(result)
        end
        @test Tuple(result["phase_id"] for result in optimizer) ==
              ("apply01", "apply02", "apply03", "apply04")
        for result in optimizer
            assert_calibrated_comparison_pass(result)
        end
        admitted =
            Kamerton._runner_train_step_state(first.configuration, first.final_inputs)
        @test admitted.state.optimizer_state.cohort_ages.update_count == UInt64(4)
        @test admitted.history.event_payload ==
              first.reset.outputs["neuron_reset_event"].bytes
        println(
            "JULIA_CHRONOLOGICAL_TRAJECTORY ",
            String(
                Kamerton._canonical_json(
                    Dict(
                        "roster" => roster,
                        "graph" => graph,
                        "optimizer" => optimizer,
                        "source_commit" => first.source.commit,
                        "source_tree" => first.source.tree,
                        "artifact_directories" =>
                            [first.artifact_directory, repeated.artifact_directory],
                    ),
                ),
            ),
        )
    end
end
