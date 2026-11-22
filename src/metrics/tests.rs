//! Unit tests for the metrics collector.

use super::*;

#[test]
fn record_generation() {
    let mut collector = MetricsCollector::new();
    collector.record_generation(10, 20, 1.0);

    let metrics = collector.get_last_generation().unwrap();
    assert_eq!(metrics.prompt_tokens, 10);
    assert_eq!(metrics.generated_tokens, 20);
    assert!((metrics.elapsed_secs - 1.0).abs() < f64::EPSILON);
    assert!((metrics.tokens_per_sec - 20.0).abs() < f64::EPSILON);
}

#[test]
fn zero_elapsed() {
    let mut collector = MetricsCollector::new();
    collector.record_generation(10, 20, 0.0);
    let metrics = collector.get_last_generation().unwrap();
    assert!((metrics.tokens_per_sec - 0.0).abs() < f64::EPSILON);
}

#[test]
fn no_generation() {
    let collector = MetricsCollector::new();
    assert!(collector.get_last_generation().is_none());
}

#[test]
fn gpu_metrics() {
    let mut collector = MetricsCollector::new();
    assert!(collector.get_gpu_metrics().is_none());

    collector.set_gpu_metrics(GpuMetrics {
        utilization_percent: 75.0,
        memory_used_mb: 8192,
        memory_total_mb: 16384,
    });

    let gpu = collector.get_gpu_metrics().unwrap();
    assert!((gpu.utilization_percent - 75.0).abs() < f64::EPSILON);
    assert_eq!(gpu.memory_used_mb, 8192);
    assert_eq!(gpu.memory_total_mb, 16384);
}

#[test]
fn generation_overwrite() {
    let mut collector = MetricsCollector::new();
    collector.record_generation(10, 5, 0.5);
    collector.record_generation(20, 10, 1.0);

    let metrics = collector.get_last_generation().unwrap();
    assert_eq!(metrics.prompt_tokens, 20);
    assert_eq!(metrics.generated_tokens, 10);
    assert!((metrics.tokens_per_sec - 10.0).abs() < f64::EPSILON);
}
