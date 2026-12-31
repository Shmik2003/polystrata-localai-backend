//! resolve_engine_cwd tests.

use super::*;

#[test]
fn resolve_engine_cwd_strata() {
    assert_eq!(
        resolve_engine_cwd("/home/user/Progs/PolyStrata/engine/strata"),
        "/home/user/Progs/PolyStrata"
    );
}

#[test]
fn resolve_engine_cwd_strata_poly() {
    assert_eq!(
        resolve_engine_cwd("/home/user/Progs/PolyStrata/engine-poly/strata-poly"),
        "/home/user/Progs/PolyStrata"
    );
}
