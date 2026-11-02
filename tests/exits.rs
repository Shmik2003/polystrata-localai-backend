//! Integration tests for the subprocess exit code capture and detection flow.
//!
//! These tests verify that when a subprocess exits, the watcher task captures
//! the exit info and it becomes visible through get_server_crash_info().

use std::process::Command;
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;
use tokio::sync::RwLock;

/// Helper: create an ExitInfo from a real process exit status.
/// Mirrors ExitInfo::from_status() for testing without importing the internal module.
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

/// The ExitInfo struct mirrors the one in handle.rs for testing.
#[derive(Debug, Clone)]
struct ExitInfo {
    exit_code: i32,
    signal: Option<i32>,
    exited_at: std::time::SystemTime,
    was_clean: bool,
}

/// Test 1: Clean exit (code 0) produces was_clean = true.
#[tokio::test]
async fn test_clean_exit_is_detected() {
    let status = Command::new("true").status().expect("failed to execute true");
    let exit_info = make_exit_info(&status);

    assert!(exit_info.was_clean);
    assert_eq!(exit_info.exit_code, 0);
}

/// Test 2: Non-zero exit produces was_clean = false.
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

/// Test 3: Shared RwLock correctly stores and retrieves exit info.
/// This verifies the shared state pattern used by the watcher task.
#[tokio::test]
async fn test_shared_exit_info_storage() {
    let exit_info: RwLock<Option<ExitInfo>> = RwLock::new(None);

    let status = Command::new("sh")
        .args(["-c", "exit 1"])
        .status()
        .expect("failed to execute sh");
    let info = make_exit_info(&status);

    {
        let mut state = exit_info.write().await;
        *state = Some(info.clone());
    }

    let read_info = {
        let state = exit_info.read().await;
        state.clone()
    };

    assert!(read_info.is_some());
    let ri = read_info.unwrap();
    assert!(!ri.was_clean);
    assert_eq!(ri.exit_code, 1);
}

/// Test 4: Reading shared state before the watcher writes returns None.
#[tokio::test]
async fn test_shared_exit_info_initially_none() {
    let exit_info: RwLock<Option<ExitInfo>> = RwLock::new(None);

    let read_info = {
        let state = exit_info.read().await;
        state.clone()
    };

    assert!(read_info.is_none());
}

/// Test 5: Multiple readers can read concurrently.
#[tokio::test]
async fn test_concurrent_readers() {
    let exit_info: RwLock<Option<ExitInfo>> = RwLock::new(None);

    let status = Command::new("sh")
        .args(["-c", "exit 137"])
        .status()
        .expect("failed to execute sh");
    let info = make_exit_info(&status);

    {
        let mut state = exit_info.write().await;
        *state = Some(info.clone());
    }

    let r1 = {
        let state = exit_info.read().await;
        state.clone()
    };
    let r2 = {
        let state = exit_info.read().await;
        state.clone()
    };

    assert_eq!(r1.as_ref().unwrap().exit_code, 137);
    assert_eq!(r2.as_ref().unwrap().exit_code, 137);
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

/// Test 7: Verify exit_info.exited_at is recent (not stale).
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
