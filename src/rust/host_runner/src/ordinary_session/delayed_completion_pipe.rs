//! Safe blocking in-memory byte pipes with bounded read deadlines for framed session controls.

use std::{
    collections::VecDeque,
    io::{self, Read, Write},
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};

struct PipeBuffer {
    bytes: VecDeque<u8>,
    closed: bool,
}

/// Blocking in-memory byte-pipe writer for framed session tests.
pub struct PipeWriter {
    shared: Arc<(Mutex<PipeBuffer>, Condvar)>,
}

/// Blocking in-memory byte-pipe reader with bounded pending-byte observation and read deadlines.
pub struct PipeReader {
    shared: Arc<(Mutex<PipeBuffer>, Condvar)>,
    deadline: Option<Instant>,
    timed_out: bool,
}

/// Creates one connected `(writer, reader)` blocking in-memory pipe pair.
#[must_use]
pub fn pipe_pair() -> (PipeWriter, PipeReader) {
    let shared = Arc::new((
        Mutex::new(PipeBuffer {
            bytes: VecDeque::new(),
            closed: false,
        }),
        Condvar::new(),
    ));
    (
        PipeWriter {
            shared: Arc::clone(&shared),
        },
        PipeReader {
            shared,
            deadline: None,
            timed_out: false,
        },
    )
}

impl PipeReader {
    /// Sets or clears the wall-clock deadline enforced by subsequent `Read::read` calls.
    pub fn set_read_deadline(&mut self, deadline: Option<Instant>) {
        self.deadline = deadline;
        self.timed_out = false;
    }

    /// Returns whether the most recent `Read::read` call exited due to its configured deadline.
    #[must_use]
    pub const fn take_timed_out(&mut self) -> bool {
        let was_timed_out = self.timed_out;
        self.timed_out = false;
        was_timed_out
    }

    /// Nonblocking check for whether any bytes are buffered or the pipe has closed.
    #[must_use]
    pub fn has_pending_bytes_now(&self) -> bool {
        let (lock, _) = &*self.shared;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        !guard.bytes.is_empty() || guard.closed
    }

    /// Returns `true` if any byte arrived or the peer closed the pipe within `window`.
    #[must_use]
    pub fn has_pending_bytes_within(&self, window: Duration) -> bool {
        let (lock, signal) = &*self.shared;
        let deadline = Instant::now() + window;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        while guard.bytes.is_empty() && !guard.closed {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let (next, outcome) = signal
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next;
            if outcome.timed_out() {
                break;
            }
        }
        !guard.bytes.is_empty() || guard.closed
    }
}

impl Write for PipeWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let (lock, signal) = &*self.shared;
        let mut guard = lock
            .lock()
            .map_err(|_| io::Error::other("pipe mutex poisoned"))?;
        guard.bytes.extend(buf);
        signal.notify_all();
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for PipeWriter {
    fn drop(&mut self) {
        let (lock, signal) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.closed = true;
        signal.notify_all();
    }
}

impl Read for PipeReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let (lock, signal) = &*self.shared;
        let mut guard = lock
            .lock()
            .map_err(|_| io::Error::other("pipe mutex poisoned"))?;
        while guard.bytes.is_empty() && !guard.closed {
            if let Some(deadline) = self.deadline {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    self.timed_out = true;
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "session frame read timed out",
                    ));
                };
                let (next, outcome) = signal
                    .wait_timeout(guard, remaining)
                    .map_err(|_| io::Error::other("pipe mutex poisoned"))?;
                guard = next;
                if outcome.timed_out() && guard.bytes.is_empty() && !guard.closed {
                    self.timed_out = true;
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "session frame read timed out",
                    ));
                }
            } else {
                guard = signal
                    .wait(guard)
                    .map_err(|_| io::Error::other("pipe mutex poisoned"))?;
            }
        }
        let count = buf.len().min(guard.bytes.len());
        for slot in buf.iter_mut().take(count) {
            if let Some(byte) = guard.bytes.pop_front() {
                *slot = byte;
            }
        }
        Ok(count)
    }
}
