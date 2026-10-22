//! Metrics collector for generation statistics.
//!
//! Tracks per-generation metrics like tokens per second, prompt processing time, etc.

use std::collections::VecDeque;

use serde::Serialize;

/// Metrics for a single generation.
#[derive(Debug, Clone, Serialize)]
pub struct GenerationMetrics {
    /// Slot ID.
    pub slot_id: i32,
    /// Tokens per second.
    pub tokens_per_second: f32,
    /// Total tokens generated.
    pub tokens_generated: i32,
    /// Prompt tokens processed.
    pub prompt_tokens_processed: i32,
}

/// Collects and stores generation metrics.
pub struct MetricsCollector {
    /// History of generation metrics.
    history: VecDeque<GenerationMetrics>,
    /// Maximum history size.
    max_history: usize,
}

impl MetricsCollector {
    /// Create a new MetricsCollector.
    pub fn new(max_history: usize) -> Self {
        Self {
            history: VecDeque::with_capacity(max_history),
            max_history,
        }
    }

    /// Record a generation's metrics.
    pub fn record_generation(
        &mut self,
        slot_id: i32,
        prompt_tokens: i32,
        generated_tokens: i32,
        elapsed_ms: f64,
    ) {
        let tokens_per_second = if elapsed_ms > 0.0 {
            (generated_tokens as f64 / elapsed_ms * 1000.0) as f32
        } else {
            0.0
        };

        let metrics = GenerationMetrics {
            slot_id,
            tokens_per_second,
            tokens_generated: generated_tokens,
            prompt_tokens_processed: prompt_tokens,
        };

        if self.history.len() >= self.max_history {
            self.history.pop_front();
        }
        self.history.push_back(metrics);
    }

    /// Get the latest generation metrics.
    pub fn get_generation_metrics(&self) -> Vec<GenerationMetrics> {
        self.history.iter().cloned().collect()
    }

    /// Get the most recent metrics, or None if no generations recorded.
    pub fn latest(&self) -> Option<&GenerationMetrics> {
        self.history.back()
    }

    /// Clear all recorded metrics.
    pub fn clear(&mut self) {
        self.history.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_and_retrieve() {
        let mut collector = MetricsCollector::new(10);
        collector.record_generation(0, 10, 20, 1000.0);

        let metrics = collector.get_generation_metrics();
        assert_eq!(metrics.len(), 1);
        assert_eq!(metrics[0].slot_id, 0);
        assert_eq!(metrics[0].tokens_generated, 20);
        assert_eq!(metrics[0].prompt_tokens_processed, 10);
        assert!((metrics[0].tokens_per_second - 20.0).abs() < f32::EPSILON);
    }

    #[test]
    fn latest() {
        let mut collector = MetricsCollector::new(10);
        collector.record_generation(0, 10, 20, 1000.0);
        collector.record_generation(1, 5, 10, 500.0);

        let latest = collector.latest().unwrap();
        assert_eq!(latest.slot_id, 1);
        assert_eq!(latest.tokens_generated, 10);
    }

    #[test]
    fn no_metrics() {
        let collector = MetricsCollector::new(10);
        assert!(collector.latest().is_none());
        assert!(collector.get_generation_metrics().is_empty());
    }

    #[test]
    fn max_history() {
        let mut collector = MetricsCollector::new(3);
        for i in 0..5 {
            collector.record_generation(i, 1, 1, 100.0);
        }
        assert_eq!(collector.history.len(), 3);
        assert_eq!(collector.history.front().unwrap().slot_id, 2);
        assert_eq!(collector.history.back().unwrap().slot_id, 4);
    }

    #[test]
    fn clear() {
        let mut collector = MetricsCollector::new(10);
        collector.record_generation(0, 10, 20, 1000.0);
        collector.clear();
        assert!(collector.history.is_empty());
    }

    #[test]
    fn zero_elapsed() {
        let mut collector = MetricsCollector::new(10);
        collector.record_generation(0, 10, 20, 0.0);
        let metrics = collector.get_generation_metrics();
        assert!((metrics[0].tokens_per_second - 0.0).abs() < f32::EPSILON);
    }
}
