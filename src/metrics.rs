//! Metrics collector for generation statistics and GPU status.
//!
//! Tracks the most recent generation metrics and GPU utilization per the v3 spec section 5.4.

use serde::Serialize;

/// Metrics for a single generation (spec section 5.4).
#[derive(Debug, Clone, Serialize)]
pub struct GenerationMetrics {
    /// Number of prompt tokens processed.
    pub prompt_tokens: u32,
    /// Number of tokens generated.
    pub generated_tokens: u32,
    /// Total elapsed time in seconds.
    pub elapsed_secs: f64,
    /// Tokens per second (generated_tokens / elapsed_secs).
    pub tokens_per_sec: f64,
}

/// GPU utilization metrics.
#[derive(Debug, Clone, Serialize)]
pub struct GpuMetrics {
    /// GPU utilization percentage (0.0–100.0).
    pub utilization_percent: f64,
    /// Memory used in megabytes.
    pub memory_used_mb: u64,
    /// Total GPU memory in megabytes.
    pub memory_total_mb: u64,
}

/// Collects and stores the latest generation and GPU metrics.
pub struct MetricsCollector {
    /// Most recent generation metrics, if any.
    last_generation: Option<GenerationMetrics>,
    /// Most recent GPU metrics, if any.
    gpu_metrics: Option<GpuMetrics>,
}

impl Default for MetricsCollector {
    fn default() -> Self {
        Self::new()
    }
}

impl MetricsCollector {
    /// Create a new MetricsCollector.
    pub fn new() -> Self {
        Self {
            last_generation: None,
            gpu_metrics: None,
        }
    }

    /// Record a generation's metrics.
    pub fn record_generation(&mut self, prompt_tokens: u32, generated_tokens: u32, elapsed: f64) {
        let tps = if elapsed > 0.0 {
            (generated_tokens as f64) / elapsed
        } else {
            0.0
        };
        self.last_generation = Some(GenerationMetrics {
            prompt_tokens,
            generated_tokens,
            elapsed_secs: elapsed,
            tokens_per_sec: tps,
        });
    }

    /// Get the most recent generation metrics, or None if no generations recorded.
    pub fn get_last_generation(&self) -> Option<&GenerationMetrics> {
        self.last_generation.as_ref()
    }

    /// Get the most recent GPU metrics, or None if not yet set.
    pub fn get_gpu_metrics(&self) -> Option<&GpuMetrics> {
        self.gpu_metrics.as_ref()
    }

    /// Set GPU metrics.
    pub fn set_gpu_metrics(&mut self, metrics: GpuMetrics) {
        self.gpu_metrics = Some(metrics);
    }
}

#[cfg(test)]
mod tests {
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
}
