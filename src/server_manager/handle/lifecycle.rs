//! `ServerHandle` lifecycle methods: crash detection, termination, and cleanup.

use crate::error::BridgeError;
use tracing::{error, info, warn};

use super::exit::ExitInfo;
use super::core::{ServerHandle, ServerState};

impl ServerHandle {
    /// Returns true if the engine is in Crashed state.
    /// Fast, lock-free read — used by every RPC handler as first check.
    #[must_use]
    pub fn is_crashed(&self) -> bool {
        matches!(*self.state.borrow(), ServerState::Crashed { .. })
    }

    /// Returns exit info if the engine has crashed (spawned servers only).
    #[must_use]
    pub fn crash_info(&self) -> Option<ExitInfo> {
        let state = self.state.borrow();
        match &*state {
            ServerState::Crashed {
                exit_info: Some(info),
                ..
            } => Some(info.clone()),
            _ => None,
        }
    }

    /// Transition the state to Crashed. Called by watcher task or health monitor.
    #[expect(dead_code)]
    pub(super) fn mark_crashed(&self, exit_info: Option<ExitInfo>) {
        let now = std::time::Instant::now();
        let _ = self.state.send_replace(ServerState::Crashed {
            exit_info,
            detected_at: now,
        });
    }

    #[must_use = "must await to handle potential errors"]
    pub async fn terminate(&mut self) -> Result<(), BridgeError> {
        // Connected (external) servers are not managed — no-op
        if self.mode.is_connected() {
            return Ok(());
        }

        self.config_file.take();
        let pid = self.pid;

        if let Some(pid) = pid {
            info!(pid = pid, "Sending SIGTERM to server process");
            #[cfg(unix)]
            {
                let _ = tokio::process::Command::new("kill")
                    .arg("-TERM")
                    .arg(pid.to_string())
                    .output()
                    .await;

                // Wait for exit notification from the watcher task.
                if let Some(ref mut rx) = self.exit_rx {
                    match tokio::time::timeout(
                        std::time::Duration::from_secs(30),
                        rx.recv(),
                    )
                    .await
                    {
                        Ok(Some(_)) => {
                            info!(pid = pid, "Server terminated gracefully");
                            return Ok(());
                        }
                        Ok(None) => {
                            warn!(pid = pid, "Exit channel closed unexpectedly");
                        }
                        Err(_) => {
                            error!(pid = pid, "Server did not exit within 30s, force killing");
                        }
                    }
                }
            }
        }

        // Force kill with SIGKILL.
        if let Some(pid) = pid {
            info!(pid = pid, "Sending SIGKILL to server process");
            #[cfg(unix)]
            {
                let _ = tokio::process::Command::new("kill")
                    .arg("-KILL")
                    .arg(pid.to_string())
                    .output()
                    .await;
            }

            if let Some(ref mut rx) = self.exit_rx {
                match tokio::time::timeout(
                    std::time::Duration::from_secs(30),
                    rx.recv(),
                )
                .await
                {
                    Ok(Some(_)) => {
                        info!(pid = pid, "Server force-killed");
                        return Ok(());
                    }
                    Ok(None) => {
                        return Err(BridgeError::ServerCrash(
                            "Exit channel closed unexpectedly".to_string(),
                        ));
                    }
                    Err(_) => {
                        return Err(BridgeError::ServerCrash(
                            "Server did not exit after SIGKILL".to_string(),
                        ));
                    }
                }
            }
        }

        Err(BridgeError::ServerCrash("Failed to terminate server".to_string()))
    }
}
