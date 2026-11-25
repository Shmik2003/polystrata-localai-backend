//! Unit tests for `ServerHandleMode`.

use super::*;

#[test]
fn spawned_mode_is_not_connected() {
    let mode = ServerHandleMode::Spawned(ServerHandleSpawned);
    assert!(!mode.is_connected());
    assert!(mode.connected_url().is_none());
}

#[test]
fn connected_mode_has_url() {
    let mode = ServerHandleMode::Connected {
        base_url: "http://example.com:8080".to_string(),
    };
    assert!(mode.is_connected());
    assert_eq!(mode.connected_url(), Some("http://example.com:8080"));
}

#[test]
fn mode_clone_is_independent() {
    let mode = ServerHandleMode::Connected {
        base_url: "http://test:9000".to_string(),
    };
    let cloned = mode.clone();
    assert!(cloned.is_connected());
    assert_eq!(cloned.connected_url(), Some("http://test:9000"));
}
