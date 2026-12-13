"""Modal dialogs: confirmation, and appending a job after previewing its plan."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Select, Static

from ..machine_interface.client import HarnessClient
from ..machine_interface.envelope import HarnessCommandError
from ..machine_interface.fields import HarnessProtocolError
from ..machine_interface.plan import PlanPreview
from .views import ResultsView

if TYPE_CHECKING:
    from .app import BenchmarkApp

BYTES_PER_MEBIBYTE = 1 << 20


class ConfirmDialog(ModalScreen[bool]):
    """Ask before an action that cannot be undone; the safe answer has the focus."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("y", "confirm", "Yes"),
        Binding("n,escape", "cancel", "No"),
    ]

    def __init__(self, title: str, body: str, confirm_label: str) -> None:
        super().__init__()
        self._title = title
        self._body = body
        self._confirm_label = confirm_label

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(self._title, classes="dialog-title")
            yield Static(Text(self._body))
            with Horizontal(classes="dialog-buttons"):
                yield Button(f"{self._confirm_label} (y)", id="confirm", variant="error")
                yield Button("Cancel (n)", id="cancel")

    def on_mount(self) -> None:
        self.query_one("#cancel", Button).focus()

    @on(Button.Pressed, "#confirm")
    def action_confirm(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#cancel")
    def action_cancel(self) -> None:
        self.dismiss(False)


def preview_text(preview: PlanPreview) -> Text:
    text = Text()
    noun = "cell" if len(preview.cells) == 1 else "cells"
    text.append(f"{preview.plan_id}", style="bold")
    text.append(
        f"  {len(preview.cells)} {noun} · sha256 {preview.plan_sha256[:12]}…\n", style="dim"
    )
    for cell in preview.cells:
        text.append(f"  {cell.cell_id}", style="#7dcfff")
        text.append(
            f"  {cell.engine_id} · {cell.backend_id} · {cell.profile_id} · {cell.operation}\n"
        )
        memory = cell.estimated_memory_bytes // BYTES_PER_MEBIBYTE
        text.append(
            f"    memory about {memory} MiB (the plan's unauthenticated hint)\n", style="dim"
        )
    return text


class AppendJobDialog(ModalScreen[str | None]):
    """Preview a plan with `plan --json`; only the previewed path can be appended."""

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, client: HarnessClient, readiness_text: Text) -> None:
        super().__init__()
        self._client = client
        self._readiness_text = readiness_text
        self._previewed_path: str | None = None

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog wide"):
            yield Label("Append a job", classes="dialog-title")
            yield Input(
                placeholder="plan path, e.g. build/benchmark/plans/<prepared plan>/plan.json",
                id="plan-path",
            )
            yield Static(
                Text("Enter a plan path and press Enter to preview it.", style="dim"),
                id="plan-preview",
            )
            yield Static(self._readiness_text, id="append-readiness")
            with Horizontal(classes="dialog-buttons"):
                yield Button("Preview", id="preview")
                yield Button("Append", id="append", variant="primary", disabled=True)
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        self.query_one("#plan-path", Input).focus()

    @on(Input.Changed, "#plan-path")
    def forget_preview(self) -> None:
        self._previewed_path = None
        self.query_one("#append", Button).disabled = True

    @on(Input.Submitted, "#plan-path")
    @on(Button.Pressed, "#preview")
    def request_preview(self) -> None:
        path = self.query_one("#plan-path", Input).value.strip()
        if path:
            self.preview(path)

    @work(exclusive=True, group="plan-preview")
    async def preview(self, path: str) -> None:
        output = self.query_one("#plan-preview", Static)
        output.update(Text(f"Previewing {path} …", style="dim"))
        try:
            preview = await self._client.preview_plan(path)
        except (HarnessCommandError, HarnessProtocolError, OSError) as error:
            output.update(Text(f"Not appendable: {error}", style="bold #f7768e"))
            return
        if self.query_one("#plan-path", Input).value.strip() != path:
            return
        output.update(preview_text(preview))
        self._previewed_path = path
        self.query_one("#append", Button).disabled = False

    @on(Button.Pressed, "#append")
    def append(self) -> None:
        if self._previewed_path is not None:
            self.dismiss(self._previewed_path)

    @on(Button.Pressed, "#cancel")
    def action_cancel(self) -> None:
        self.dismiss(None)


def request_results(app: BenchmarkApp) -> None:
    if app.query_one("#results-job", Select).value is Select.NULL:
        app.query_one(ResultsView).show_message("Choose a job before loading results.")
        return
    if app.stream_state == "live" and not app.runner_active():
        app.load_results()
        return
    observation = (
        "A runner is active (it holds the queue's runner lock)."
        if app.runner_active()
        else "The stream is not live, so runner activity is unknown."
    )
    dialog = ConfirmDialog(
        "Load results while a job may run?",
        f"{observation} Loading results runs "
        "`report --json`, which re-verifies every complete result bundle and adds CPU load "
        "while a measurement may be timed.",
        "Load anyway",
    )
    app.push_screen(dialog, app.results_answered)
