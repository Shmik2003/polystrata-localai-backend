//! Exit information for terminated `PolyStrata` subprocesses.

use std::process::ExitStatus;
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;

/// Captured exit information from a terminated `PolyStrata` subprocess.
#[derive(Debug, Clone, PartialEq)]
pub struct ExitInfo {
    /// The process exit code (0 = success, non-zero = error).
    /// On Unix, signal-based deaths use negative codes.
    pub exit_code: i32,
    /// The signal that terminated the process (Unix only, None on Windows).
    pub signal: Option<i32>,
    /// When the process exited.
    pub exited_at: std::time::SystemTime,
    /// Whether the process exited cleanly (exit code 0).
    pub was_clean: bool,
}

impl ExitInfo {
    pub(super) fn from_status(status: &ExitStatus) -> Self {
        Self {
            exit_code: status.code().unwrap_or(-1),
            #[cfg(unix)]
            signal: status.signal(),
            #[cfg(not(unix))]
            signal: None,
            exited_at: std::time::SystemTime::now(),
            was_clean: status.code() == Some(0),
        }
    }
}
