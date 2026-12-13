//! Private close-on-exec protocol descriptors; native stdout is redirected before provider work.

use super::SessionError;
use std::fs::File;

/// Protocol endpoints with independent ownership for the process lifetime.
pub struct ProcessChannels {
    /// Captured controller input; FINISH requires its EOF before publication.
    pub input: File,
    /// Captured original stdout, used only for framed responses.
    pub output: File,
}

impl ProcessChannels {
    /// Captures Linux pipe descriptors safely and diverts unframed native output to stderr.
    /// # Errors
    /// Refuses unsupported hosts or descriptor duplication/redirection failures.
    #[cfg(target_os = "linux")]
    pub fn capture() -> Result<Self, SessionError> {
        let input = rustix::stdio::stdin()
            .try_clone_to_owned()
            .map_err(|_| SessionError::Io)?;
        let output = rustix::stdio::stdout()
            .try_clone_to_owned()
            .map_err(|_| SessionError::Io)?;
        rustix::stdio::dup2_stdout(rustix::stdio::stderr()).map_err(|_| SessionError::Io)?;
        Ok(Self {
            input: File::from(input),
            output: File::from(output),
        })
    }

    /// Ordinary finite and WASM consumers remain portable; interactive sessions require Linux.
    #[cfg(not(target_os = "linux"))]
    pub fn capture() -> Result<Self, SessionError> {
        Err(SessionError::Usage)
    }
}
