use super::*;

#[test]
fn exit_info_from_status_clean_exit() {
    // We can't directly create an ExitStatus, but we can use the
    // process exit status of this own test process.
    let status = std::process::Command::new("true")
        .status()
        .expect("failed to execute true");
    let exit_info = ExitInfo::from_status(&status);
    assert!(exit_info.was_clean);
    assert_eq!(exit_info.exit_code, 0);
}

#[test]
fn exit_info_from_status_nonzero_exit() {
    let status = std::process::Command::new("sh")
        .args(["-c", "exit 42"])
        .status()
        .expect("failed to execute sh");
    let exit_info = ExitInfo::from_status(&status);
    assert!(!exit_info.was_clean);
    assert_eq!(exit_info.exit_code, 42);
}

#[test]
fn exit_info_from_status_nonzero_exit_other() {
    let status = std::process::Command::new("sh")
        .args(["-c", "exit 1"])
        .status()
        .expect("failed to execute sh");
    let exit_info = ExitInfo::from_status(&status);
    assert!(!exit_info.was_clean);
    assert_eq!(exit_info.exit_code, 1);
}

#[cfg(unix)]
#[test]
fn exit_info_from_status_signal_death() {
    use std::os::unix::process::ExitStatusExt;
    // Kill a background process with SIGKILL (signal 9)
    let mut child = std::process::Command::new("sleep")
        .arg("10")
        .spawn()
        .expect("failed to spawn sleep");
    let pid = child.id();
    assert!(nix::sys::signal::kill(
        nix::unistd::Pid::from_raw(pid as i32),
        nix::sys::signal::SIGKILL
    )
    .is_ok());
    let status = child.wait().expect("failed to wait on sleep");
    assert!(status.signal().is_some());
    let exit_info = ExitInfo::from_status(&status);
    assert!(!exit_info.was_clean);
    assert_eq!(exit_info.signal, Some(9)); // SIGKILL = 9
}

#[test]
fn exit_info_exited_at_is_set() {
    let status = std::process::Command::new("true")
        .status()
        .expect("failed to execute true");
    let exit_info = ExitInfo::from_status(&status);
    // exited_at should be a valid time close to now
    let now = std::time::SystemTime::now();
    let elapsed = now
        .duration_since(exit_info.exited_at)
        .unwrap_or_default();
    assert!(elapsed.as_millis() < 1000, "exited_at should be recent");
}

#[test]
fn handle_mode_enum_spawned_variant() {
    use crate::server_manager::handle_mode::ServerHandleMode;
    let mode = ServerHandleMode::Spawned(
        crate::server_manager::handle_mode::ServerHandleSpawned,
    );
    assert!(!mode.is_connected());
    assert!(matches!(mode, ServerHandleMode::Spawned(_)));
}

#[test]
fn handle_mode_enum_connected_variant() {
    use crate::server_manager::handle_mode::ServerHandleMode;
    let mode = ServerHandleMode::Connected {
        base_url: "http://external:8080".to_string(),
    };
    assert!(mode.is_connected());
    assert!(matches!(mode, ServerHandleMode::Connected { .. }));
}
