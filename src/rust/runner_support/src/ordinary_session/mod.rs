//! Closed ordinary session control, without clocks, numerical work or engine selection.

mod channels;
/// Common real-pipe controls, using explicit engine-owned requests, binary and source setup.
#[cfg(any(test, feature = "test-support"))]
pub mod pipe_test_support;
mod source;
mod wire;
pub use channels::ProcessChannels;
pub use source::{authenticate_source_binding, committed_report_reference};
pub use wire::{Command, Open, read_frame, write_frame};

pub use kamerton_contracts::v1::MAXIMUM_SESSION_WORK;
use kamerton_contracts::v1::{
    ProtocolJsonValue,
    snapshot_json::{object, string},
};

/// Non-cyclic training retains exact completion; forward and cyclic train sessions allow a positive prefix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionWorkMode {
    /// Every declared operation must complete before publication.
    Exact,
    /// A positive witnessed prefix (forward or cyclic train) may finish within the declared maximum.
    PositivePrefix,
}

impl SessionWorkMode {
    /// Returns whether this mode admits the widened ceiling and positive-prefix FINISH.
    #[must_use]
    pub const fn is_positive_prefix(self) -> bool {
        matches!(self, Self::PositivePrefix)
    }

    /// Returns the closed parser bound without requesting or preparing this many operations.
    #[must_use]
    pub const fn maximum(self) -> usize {
        match self {
            Self::Exact => 4096,
            Self::PositivePrefix => MAXIMUM_SESSION_WORK,
        }
    }

    /// Checks final actual work, independent of numerical state or publication.
    #[must_use]
    pub fn permits_finish(self, completed: usize, limit: usize) -> bool {
        completed != 0 && completed <= limit && (self.is_positive_prefix() || completed == limit)
    }
}

/// Existing pre-report process taxonomy: invalid controls are usage, failed bytes are I/O.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionError {
    /// A closed control, order or work bound differs.
    Usage,
    /// Framed bytes, source custody or a response could not be authenticated/read/written.
    Io,
}

impl SessionError {
    /// Returns the ordinary process exit classification.
    #[must_use]
    pub const fn exit_code(self) -> u8 {
        match self {
            Self::Usage => 2,
            Self::Io => 4,
        }
    }
}

/// One nonce and cumulative allowance. A failed outstanding RUN cannot be retried.
pub struct Session {
    session_id: Box<str>,
    limit: usize,
    sequence: u64,
    completed: usize,
    outstanding: Option<usize>,
    terminal: bool,
    work_mode: SessionWorkMode,
}

impl Session {
    /// Binds immutable OPEN controls before preparing or executing any numerical work.
    #[must_use]
    pub fn new(open: &Open) -> Self {
        Self::with_work_mode(open, SessionWorkMode::Exact)
    }

    /// Binds an explicit session work mode (exact completion or positive-prefix allowance).
    #[must_use]
    pub fn with_work_mode(open: &Open, work_mode: SessionWorkMode) -> Self {
        Self {
            session_id: open.session_id.clone(),
            limit: open.work_limit,
            sequence: 0,
            completed: 0,
            outstanding: None,
            terminal: false,
            work_mode,
        }
    }

    /// Returns the same parser/completion mode selected before OPEN admission.
    #[must_use]
    pub const fn work_mode(&self) -> SessionWorkMode {
        self.work_mode
    }

    /// Projects READY with the authenticated complete source carrier, not a three-field summary.
    #[must_use]
    pub fn ready(&self, digest: &str, source: ProtocolJsonValue) -> ProtocolJsonValue {
        self.response(
            "ready",
            vec![
                ("initial_request_sha256", string(digest)),
                ("source_binding", source),
                ("session_work_limit", number(self.limit as u64)),
            ],
        )
    }

    /// Admits the next exact command, reserving work before the engine call.
    /// # Errors
    /// Refuses replay/order, partial-failure reuse, excess work or early FINISH.
    pub fn accept(&mut self, command: &Command) -> Result<(), SessionError> {
        if self.terminal || self.outstanding.is_some() || command.sequence() != self.sequence + 1 {
            return Err(SessionError::Usage);
        }
        match *command {
            Command::Run { count, .. } => self.accept_run(count)?,
            Command::Finish { .. } => {
                if !self.work_mode.permits_finish(self.completed, self.limit) {
                    return Err(SessionError::Usage);
                }
                self.terminal = true;
            }
            Command::Empty { .. } => {}
        }
        self.sequence = command.sequence();
        Ok(())
    }

    fn accept_run(&mut self, count: usize) -> Result<(), SessionError> {
        if count == 0 || count > self.limit - self.completed {
            if self.work_mode.is_positive_prefix() {
                self.terminal = true;
            }
            return Err(SessionError::Usage);
        }
        self.outstanding = Some(count);
        Ok(())
    }

    /// Validates actual cumulative owner completions before constructing an ACK.
    /// # Errors
    /// Refuses a missing/short/extra completion and leaves the outstanding work poisoned.
    pub fn completed(&mut self, actual: u64) -> Result<ProtocolJsonValue, SessionError> {
        let count = self.outstanding.ok_or(SessionError::Usage)?;
        if actual != (self.completed + count) as u64 {
            return Err(SessionError::Io);
        }
        self.completed += count;
        self.outstanding = None;
        Ok(self.response(
            "completed",
            vec![
                ("completed_work", number(count as u64)),
                ("completed_total_work", number(actual)),
            ],
        ))
    }

    /// Projects the accepted EMPTY acknowledgement without calling any numerical owner.
    #[must_use]
    pub fn empty(&self) -> ProtocolJsonValue {
        self.response("empty", Vec::new())
    }

    /// Projects a successfully committed FINISH report reference.
    #[must_use]
    pub fn finished(&self, report: ProtocolJsonValue) -> ProtocolJsonValue {
        self.response(
            "finished",
            vec![
                ("completed_total_work", number(self.completed as u64)),
                ("report", report),
            ],
        )
    }

    fn response(
        &self,
        kind: &str,
        mut fields: Vec<(&str, ProtocolJsonValue)>,
    ) -> ProtocolJsonValue {
        fields.extend([
            ("kind", string(kind)),
            ("sequence", number(self.sequence)),
            ("session_id", string(&self.session_id)),
        ]);
        object(fields)
    }
}

fn number(value: u64) -> ProtocolJsonValue {
    ProtocolJsonValue::Number(value.to_string().into_boxed_str())
}

// Linux-only rustix stdio descriptor duplication; non-Linux targets refuse interactive capture.
#[cfg(all(test, target_os = "linux"))]
mod when_protocol_channels_are_isolated_tests;
#[cfg(test)]
mod when_session_controls_are_exercised_tests;
#[cfg(test)]
mod when_source_custody_is_checked_tests;
