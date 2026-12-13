//! Completion-gate synchronization and detached-session wrapper for delayed-completion controls.

use super::pipe::PipeReader;
use crate::ordinary_session::PreparedSession;
use std::{
    cell::RefCell,
    marker::PhantomData,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

struct GateTicketState {
    released: bool,
}

/// Shared synchronization ticket held by an injected completion primitive until release or abort.
struct GateTicket {
    state: Mutex<GateTicketState>,
    signal: Condvar,
}

impl GateTicket {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(GateTicketState { released: false }),
            signal: Condvar::new(),
        })
    }

    fn release(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.released = true;
        self.signal.notify_all();
    }

    fn wait(&self, aborted: &AtomicBool) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !guard.released && !aborted.load(Ordering::Acquire) {
            guard = self.signal.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        !aborted.load(Ordering::Acquire)
    }
}

struct GateShared {
    aborted: AtomicBool,
    pending_tickets: Mutex<Vec<Arc<GateTicket>>>,
}

impl GateShared {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            aborted: AtomicBool::new(false),
            pending_tickets: Mutex::new(Vec::new()),
        })
    }

    fn register(&self, ticket: Arc<GateTicket>) {
        let mut guard = self
            .pending_tickets
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.aborted.load(Ordering::Acquire) {
            ticket.release();
        } else {
            guard.push(ticket);
        }
    }

    fn abort_all(&self) {
        self.aborted.store(true, Ordering::Release);
        let tickets = {
            let mut guard = self
                .pending_tickets
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        for ticket in tickets {
            ticket.release();
        }
    }
}

/// Parent-side controller observing, releasing, or aborting in-flight completion holds.
pub struct CompletionGateController {
    entered: Receiver<Arc<GateTicket>>,
    shared: Arc<GateShared>,
    held: Vec<Arc<GateTicket>>,
}

/// Worker-side gate handle injected into a completion primitive to pause resolution until release.
#[derive(Clone)]
pub struct CompletionGateHook {
    entered: SyncSender<Arc<GateTicket>>,
    shared: Arc<GateShared>,
}

impl CompletionGateHook {
    /// Signals entry into one completion wait and blocks until released or aborted.
    ///
    /// Returns `true` on normal release and `false` if aborted during error cleanup.
    pub fn wait_until_released(&self) -> bool {
        if self.shared.aborted.load(Ordering::Acquire) {
            return false;
        }
        let ticket = GateTicket::new();
        self.shared.register(Arc::clone(&ticket));
        if self.entered.send(Arc::clone(&ticket)).is_err() {
            return false;
        }
        ticket.wait(&self.shared.aborted)
    }
}

/// Creates a synchronized `(controller, hook)` pair for delaying injected completion primitives.
#[must_use]
pub fn completion_gate_pair() -> (CompletionGateController, CompletionGateHook) {
    let (entered_tx, entered_rx) = mpsc::sync_channel(16);
    let shared = GateShared::new();
    (
        CompletionGateController {
            entered: entered_rx,
            shared: Arc::clone(&shared),
            held: Vec::new(),
        },
        CompletionGateHook {
            entered: entered_tx,
            shared,
        },
    )
}

impl CompletionGateController {
    /// Waits for the next completion primitive to block, or fails early if bytes arrive on output.
    ///
    /// # Errors
    /// Returns an error if early output bytes arrive, the worker disconnects, or `timeout` elapses.
    pub fn wait_until_blocked_or_early_output(
        &mut self,
        from_session: &PipeReader,
        hold: usize,
        timeout: Duration,
    ) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        let poll_slice = Duration::from_millis(10);
        loop {
            if from_session.has_pending_bytes_now() {
                return Err(format!(
                    "RUN ACK arrived early before completion hold {hold} was entered"
                ));
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return Err(format!(
                    "completion primitive hold {hold} was not entered within {timeout:?}"
                ));
            };
            match self.entered.recv_timeout(remaining.min(poll_slice)) {
                Ok(ticket) => {
                    self.held.push(ticket);
                    return Ok(());
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    if from_session.has_pending_bytes_now() {
                        return Err(format!(
                            "RUN ACK arrived early before completion hold {hold} was entered"
                        ));
                    }
                    return Err(format!(
                        "session worker exited before entering completion hold {hold}"
                    ));
                }
            }
        }
    }

    /// Releases the most recently held completion primitive.
    ///
    /// # Errors
    /// Returns an error if no completion primitive is currently held.
    pub fn release(&mut self) -> Result<(), String> {
        let ticket = self
            .held
            .pop()
            .ok_or_else(|| "no held completion primitive to release".to_owned())?;
        ticket.release();
        Ok(())
    }

    /// Aborts and wakes every currently held or future completion wait so workers always exit.
    pub fn abort_all(&mut self) {
        self.shared.abort_all();
        for ticket in self.held.drain(..) {
            ticket.release();
        }
        while let Ok(ticket) = self.entered.try_recv() {
            ticket.release();
        }
    }
}

impl Drop for CompletionGateController {
    fn drop(&mut self) {
        self.abort_all();
    }
}

std::thread_local! {
    static ACTIVE_GATE: RefCell<Option<CompletionGateHook>> = const { RefCell::new(None) };
}

/// Scoped RAII guard removing the active test-session gate handle on drop.
pub struct CompletionGateGuard;

impl Drop for CompletionGateGuard {
    fn drop(&mut self) {
        ACTIVE_GATE.with(|gate| *gate.borrow_mut() = None);
    }
}

/// Installs `hook` on the current session thread so test `SessionEngine::prepare` can inject it.
#[must_use]
pub fn install_completion_gate(hook: CompletionGateHook) -> CompletionGateGuard {
    ACTIVE_GATE.with(|gate| *gate.borrow_mut() = Some(hook));
    CompletionGateGuard
}

/// Returns the `CompletionGateHook` installed for the current test session thread, if any.
#[must_use]
pub fn current_completion_gate() -> Option<CompletionGateHook> {
    ACTIVE_GATE.with(|gate| gate.borrow().clone())
}

/// Negative-control wrapper running a real `PreparedSession` on an owned thread without waiting
/// for `run` to finish before acknowledging `RUN`, proving detached waits fail the control.
pub struct DetachedPrepared<Failure> {
    commands: Option<Sender<usize>>,
    worker: Option<JoinHandle<()>>,
    completed: usize,
    _failure: PhantomData<Failure>,
}

impl<Failure: Send + 'static> DetachedPrepared<Failure> {
    /// Constructs a real `PreparedSession` on a dedicated engine thread and detaches `run` calls.
    ///
    /// # Errors
    /// Returns the underlying engine preparation failure if initialization fails.
    pub fn spawn<Prepared, Build, Disconnect>(
        build: Build,
        on_disconnect: Disconnect,
    ) -> Result<Self, Failure>
    where
        Prepared: PreparedSession<Failure = Failure>,
        Build: FnOnce() -> Result<Prepared, Failure> + Send + 'static,
        Disconnect: FnOnce() -> Failure,
    {
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let (cmd_tx, cmd_rx) = mpsc::channel::<usize>();
        let worker = thread::spawn(move || {
            let mut prepared = match build() {
                Ok(prepared) => {
                    let _ = ready_tx.send(Ok(()));
                    prepared
                }
                Err(failure) => {
                    let _ = ready_tx.send(Err(failure));
                    return;
                }
            };
            while let Ok(count) = cmd_rx.recv() {
                let _ = prepared.run(count);
            }
        });
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                commands: Some(cmd_tx),
                worker: Some(worker),
                completed: 0,
                _failure: PhantomData,
            }),
            Ok(Err(failure)) => {
                let _ = worker.join();
                Err(failure)
            }
            Err(_) => {
                let _ = worker.join();
                Err(on_disconnect())
            }
        }
    }
}

impl<Failure> Drop for DetachedPrepared<Failure> {
    fn drop(&mut self) {
        self.commands = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl<Failure> PreparedSession for DetachedPrepared<Failure> {
    type Product = ();
    type Failure = Failure;

    fn run(&mut self, count: usize) -> Result<u64, Failure> {
        if let Some(commands) = &self.commands {
            let _ = commands.send(count);
        }
        self.completed += count;
        Ok(self.completed as u64)
    }

    fn finish(self) -> Result<(), Failure> {
        Ok(())
    }
}
