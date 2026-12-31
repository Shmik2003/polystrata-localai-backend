//! Process spawning helpers: builds the tokio Command and optional config temp-file.

use crate::error::BridgeError;

use super::super::config::ServerConfig;
use super::super::config_builder::{build_polystrata_config, write_config_to_temp};

/// Derive the bind host for the subprocess: when `share_webui` is true, use `0.0.0.0`;
/// otherwise fall back to the config's own host (always `127.0.0.1` after SSRF validation).
fn bind_host(config: &ServerConfig) -> String {
    if config.share_webui {
        "0.0.0.0".to_string()
    } else {
        config.host.clone()
    }
}

/// Build the tokio Command and optional config temp-file for a spawned server.
///
/// Returns `(command, config_file_holder)` where `config_file_holder`
/// keeps the `NamedTempFile` alive so it isn't deleted until the handle is dropped.
pub(super) fn build_command_and_config(
    config: &ServerConfig,
) -> Result<(tokio::process::Command, Option<tempfile::NamedTempFile>), BridgeError> {
    let is_mock = config.mock_scripts.is_some();

    if is_mock {
        // Mock mode: spawn with --engine mock and scripted responses
        let host = bind_host(config);
        tracing::info!(
            python_exe = %config.python_exe, server_script = %config.server_script,
            port = config.port, host = %host,
            script_count = config.mock_scripts.as_ref().unwrap().len(),
            "Spawning PolyStrata mock server"
        );

        let mut cmd = tokio::process::Command::new(&config.python_exe);
        cmd.arg(&config.server_script)
            .arg("--engine")
            .arg("mock")
            .arg("--port")
            .arg(config.port.to_string())
            .arg("--host")
            .arg(&host);

        for script in config.mock_scripts.as_ref().unwrap() {
            cmd.arg("--script").arg(script);
        }

        if config.mock_lazy {
            cmd.arg("--lazy");
        }

        cmd.current_dir(config.cwd());
        cmd.env("PYTHONUNBUFFERED", "1");
        // No LD_LIBRARY_PATH needed for mock
        for (key, value) in &config.env {
            cmd.env(key, value);
        }
        cmd.stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());

        Ok((cmd, None))
    } else {
        // Production mode
        let json_config = build_polystrata_config(config);
        let config_json = serde_json::to_string_pretty(&json_config)
            .expect("serialize polystrata config to JSON");
        let (config_file, config_path) = write_config_to_temp(&json_config)?;

        tracing::debug!(
            model = %config.model_name,
            config_path = %config_path,
            config = %config_json,
            "PolyStrata config"
        );

        let host = bind_host(config);
        let mut cmd = tokio::process::Command::new(&config.python_exe);
        cmd.arg(&config.server_script)
            .arg("--engine")
            .arg("strata")
            .arg("--config")
            .arg(&config_path)
            .arg("--port")
            .arg(config.port.to_string())
            .arg("--host")
            .arg(&host);

        tracing::info!(
            python_exe = %config.python_exe, server_script = %config.server_script,
            engine = %config.engine, config_path = %config_path,
            port = config.port, host = %host,
            "Spawning PolyStrata HTTP server"
        );

        cmd.current_dir(config.cwd());
        cmd.env("PYTHONUNBUFFERED", "1");
        if !config.lib_dirs.is_empty() {
            cmd.env("LD_LIBRARY_PATH", config.lib_dirs.join(":"));
        }
        for (key, value) in &config.env {
            cmd.env(key, value);
        }
        cmd.stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());

        Ok((cmd, Some(config_file)))
    }
}
