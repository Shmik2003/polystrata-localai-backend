// This module is a re-export of the public mock module for the library's own tests.
// The actual `MockServerGuard` implementation lives in `super::mock` so integration
// tests can also use it.
pub use crate::server_manager::mock::MockServerGuard;
