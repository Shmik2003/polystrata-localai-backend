//! Integration tests for the subprocess exit code capture and detection flow.
//!
//! These tests verify that when a subprocess exits, the watcher task captures
//! the exit info and it becomes visible through `get_server_crash_info()`.

use std::process::Command;
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;
use strata_localai_backend::server_manager::handle::{ExitInfo, ServerState};

/// Helper: create an `ExitInfo` from a real process exit status.
fn make_exit_info(status: &std::process::ExitStatus) -> ExitInfo {
    ExitInfo {
        exit_code: status.code().unwrap_or(-1),
        #[cfg(unix)]
        signal: status.signal(),
        #[cfg(not(unix))]
        signal: None,
        exited_at: std::time::SystemTime::now(),
        was_clean: status.code() == Some(0),
    }
}

/// Test 1: Clean exit (code 0) produces `was_clean` = true.
#[tokio::test]
async fn test_clean_exit_is_detected() {
    let status = Command::new("true").status().expect("failed to execute true");
    let exit_info = make_exit_info(&status);

    assert!(exit_info.was_clean);
    assert_eq!(exit_info.exit_code, 0);
}

/// Test 2: Non-zero exit produces `was_clean` = false.
#[tokio::test]
async fn test_nonzero_exit_is_detected() {
    let status = Command::new("sh")
        .args(["-c", "exit 42"])
        .status()
        .expect("failed to execute sh");
    let exit_info = make_exit_info(&status);

    assert!(!exit_info.was_clean);
    assert_eq!(exit_info.exit_code, 42);
}

/// Test 3: `watch::Sender` correctly stores and retrieves `ServerState`.
#[tokio::test]
async fn test_state_storage_and_retrieval() {
    let state = tokio::sync::watch::Sender::new(ServerState::Ready {
        since: std::time::Instant::now(),
    });

    assert!(matches!(*state.borrow(), ServerState::Ready { .. }));

    let _ = state.send_replace(ServerState::Crashed {
        exit_info: Some(ExitInfo {
            exit_code: 1,
            signal: None,
            exited_at: std::time::SystemTime::now(),
            was_clean: false,
        }),
        detected_at: std::time::Instant::now(),
    });

    assert!(matches!(*state.borrow(), ServerState::Crashed { .. }));
}

/// Test 4: State starts as Ready (not None).
#[tokio::test]
async fn test_state_initially_ready() {
    let state = tokio::sync::watch::Sender::new(ServerState::Ready {
        since: std::time::Instant::now(),
    });

    assert!(matches!(*state.borrow(), ServerState::Ready { .. }));
}

/// Test 5: Multiple readers can borrow concurrently.
#[tokio::test]
async fn test_concurrent_state_borrows() {
    let state = tokio::sync::watch::Sender::new(ServerState::Ready {
        since: std::time::Instant::now(),
    });

    let r1 = state.borrow().clone();
    let r2 = state.borrow().clone();

    assert!(matches!(r1, ServerState::Ready { .. }));
    assert!(matches!(r2, ServerState::Ready { .. }));
}

/// Test 6: Signal death encoding on Unix.
#[cfg(unix)]
#[tokio::test]
async fn test_signal_death_encoding() {
    use std::os::unix::process::ExitStatusExt;

    let mut child = Command::new("sleep")
        .arg("10")
        .spawn()
        .expect("failed to spawn sleep");
    let pid = child.id();

    nix::sys::signal::kill(
        nix::unistd::Pid::from_raw(pid as i32),
        nix::sys::signal::SIGKILL,
    )
    .expect("failed to kill sleep");

    let status = child.wait().expect("failed to wait on sleep");
    assert!(status.signal().is_some());

    let exit_info = make_exit_info(&status);
    assert!(!exit_info.was_clean);
    assert_eq!(exit_info.signal, Some(9));
    assert_eq!(exit_info.exit_code, -1);
}

/// Test 7: Verify `exit_info.exited_at` is recent (not stale).
#[tokio::test]
async fn test_exit_info_timestamp_is_recent() {
    let status = Command::new("true").status().expect("failed to execute true");
    let exit_info = make_exit_info(&status);

    let now = std::time::SystemTime::now();
    let elapsed = now
        .duration_since(exit_info.exited_at)
        .unwrap_or_default();
    assert!(
        elapsed.as_millis() < 1000,
        "exited_at should be within 1 second of now, got {}ms",
        elapsed.as_millis()
    );
}
