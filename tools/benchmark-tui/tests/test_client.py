"""The exact harness command lines the client builds for each operation."""

from __future__ import annotations

import pytest
from kamerton_benchmark_tui.machine_interface.client import HarnessClient
from recorded_harness import LOCATION, RecordedTransport, recorded_client, run

LOCATION_ARGUMENTS = [
    "--repository-root",
    "/repository",
    "--state-root",
    "build/benchmark/tui",
]
CHANGE_ARGUMENTS = ["--client-request-id", "tui-test-request", "--actor", "operator"]


def test_should_send_the_seen_revision_and_audit_label_when_appending_a_job() -> None:
    # Given:
    transport = RecordedTransport({("queue", "add"): "queue-add-educational.json"})
    client = recorded_client(transport)
    plan = "tools/benchmark-tui/tests/plans/dotnet-educational-forward.json"

    # When:
    async def scenario() -> None:
        await client.append_job(plan, 0)

    run(scenario)

    # Then:
    assert transport.calls == [
        [
            "queue",
            "add",
            "--plan",
            plan,
            "--expected-revision",
            "0",
            *CHANGE_ARGUMENTS,
            *LOCATION_ARGUMENTS,
            "--json",
        ]
    ]


def test_should_ask_the_harness_to_cancel_when_a_job_is_stopped() -> None:
    # Given:
    transport = RecordedTransport({("queue", "cancel"): "queue-cancel.json"})
    client = recorded_client(transport)

    # When:
    async def scenario() -> None:
        await client.stop_job("job-424fffdc5f8a535f83c2829e", 7)

    run(scenario)

    # Then:
    assert transport.calls[0][:6] == [
        "queue",
        "cancel",
        "--job-id",
        "job-424fffdc5f8a535f83c2829e",
        "--expected-revision",
        "7",
    ]


def test_should_follow_the_event_stream_without_json_flag_when_watching() -> None:
    # Given:
    transport = RecordedTransport({})
    client = recorded_client(transport)

    # When:
    async def scenario() -> None:
        await client.open_watch()

    run(scenario)

    # Then:
    assert transport.calls == [["watch", "--jsonl", "--follow", *LOCATION_ARGUMENTS]]


@pytest.mark.parametrize(
    "actor",
    [
        pytest.param("", id="empty"),
        pytest.param("user name", id="space"),
        pytest.param("person/role", id="path"),
        pytest.param("a" * 65, id="too-long"),
    ],
)
def test_should_refuse_construction_when_the_actor_is_not_a_valid_audit_label(actor: str) -> None:
    # Given:
    transport = RecordedTransport({})

    # When:
    with pytest.raises(ValueError, match="actor") as raised:
        HarnessClient(transport, LOCATION, actor)

    # Then:
    assert "actor" in str(raised.value)
