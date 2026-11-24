// ============================================================================
// ToolCallIndexTracker unit tests
// ============================================================================

#[test]
fn tool_call_index_tracker_first_call_allocates_index_0() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    // Use "tc_" prefix to avoid matching the regex ^call_(\d+)$ in
    // get_or_create_index, which would return the numeric suffix instead
    // of allocating a fresh index.
    assert_eq!(tracker.get_or_create_index("tc_a"), 0);
}

#[test]
fn tool_call_index_tracker_same_call_id_returns_same_index() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    assert_eq!(tracker.get_or_create_index("tc_a"), 0);
    assert_eq!(tracker.get_or_create_index("tc_a"), 0);
    assert_eq!(tracker.get_or_create_index("tc_a"), 0);
}

#[test]
fn tool_call_index_tracker_different_call_ids_get_different_indices() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    assert_eq!(tracker.get_or_create_index("tc_a"), 0);
    assert_eq!(tracker.get_or_create_index("tc_b"), 1);
    assert_eq!(tracker.get_or_create_index("tc_c"), 2);
}

#[test]
fn tool_call_index_tracker_mixed_same_and_different() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    assert_eq!(tracker.get_or_create_index("call_a"), 0);
    assert_eq!(tracker.get_or_create_index("call_b"), 1);
    assert_eq!(tracker.get_or_create_index("call_a"), 0); // same as first
    assert_eq!(tracker.get_or_create_index("call_c"), 2);
    assert_eq!(tracker.get_or_create_index("call_b"), 1); // same as second
}

#[test]
fn tool_call_index_tracker_empty_call_id_still_works() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    assert_eq!(tracker.get_or_create_index(""), 0);
    assert_eq!(tracker.get_or_create_index(""), 0);
    assert_eq!(tracker.get_or_create_index("call_1"), 1);
}

#[test]
fn tool_call_index_tracker_many_calls_scale_correctly() {
    let mut tracker = crate::grpc::ToolCallIndexTracker::new();
    for i in 0..100 {
        let expected = i;
        assert_eq!(tracker.get_or_create_index(&format!("call_{i}")), expected);
    }
}
