//! gRPC service implementation for the LocalAI Backend.
//!
//! Implements the Backend service trait with real engine communication.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use futures::stream::Stream;
use tokio::sync::{mpsc, Mutex};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status, Streaming};

use crate::backend;
use crate::engine_manager::EngineManager;
use crate::engine_protocol::{
    build_bgen_command, build_chat_prompt, build_gen_command, build_sampling_params,
    build_simple_prompt,
};
use crate::error::BridgeError;
use crate::metrics::MetricsCollector;

/// Implements the LocalAI Backend gRPC service.
pub struct BackendServiceImpl {
    /// Engine manager for model lifecycle.
    engine_manager: Arc<Mutex<EngineManager>>,
    /// Metrics collector.
    metrics: Arc<Mutex<MetricsCollector>>,
}

impl BackendServiceImpl {
    /// Create a new BackendServiceImpl.
    pub fn new(engine_manager: EngineManager) -> Self {
        Self {
            engine_manager: Arc::new(Mutex::new(engine_manager)),
            metrics: Arc::new(Mutex::new(MetricsCollector::new(100))),
        }
    }

    /// Build a GEN or BGEN command based on active request count.
    async fn build_command(
        &self,
        max_new: u32,
        sampling_keys: &str,
        token_ids: &[u32],
    ) -> Result<(String, bool), BridgeError> {
        let manager = self.engine_manager.lock().await;
        let use_batch = manager.has_active_requests();
        drop(manager);

        let cmd = if use_batch {
            // Use BGEN (batch mode) since there's already an active request
            build_bgen_command(0, max_new, sampling_keys, token_ids)
        } else {
            // Use GEN (solo mode) for first request
            build_gen_command(max_new, sampling_keys, token_ids)
        };

        Ok((cmd, use_batch))
    }
}

// ============================================================================
// Helper stream types for streaming RPCs
// ============================================================================

macro_rules! stub_stream {
    ($name:ident, $item:ty) => {
        pub struct $name {
            _marker: std::marker::PhantomData<$item>,
        }

        impl Stream for $name {
            type Item = Result<$item, Status>;

            fn poll_next(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
                Poll::Pending
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self {
                    _marker: std::marker::PhantomData,
                }
            }
        }
    };
}

stub_stream!(PredictStreamStream, backend::Reply);
stub_stream!(AudioTranscriptionStreamStream, backend::TranscriptStreamResponse);
stub_stream!(AudioTranscriptionLiveStream, backend::TranscriptLiveResponse);
stub_stream!(TTSStreamStream, backend::Reply);
stub_stream!(AudioTransformStreamStream, backend::AudioTransformFrameResponse);
stub_stream!(AudioToAudioStreamStream, backend::AudioToAudioResponse);
stub_stream!(FineTuneProgressStream, backend::FineTuneProgressUpdate);
stub_stream!(QuantizationProgressStream, backend::QuantizationProgressUpdate);
stub_stream!(ForwardStream, backend::ForwardReply);

// ============================================================================
// Health & Status
// ============================================================================

#[tonic::async_trait]
impl backend::backend_server::Backend for BackendServiceImpl {
    type PredictStreamStream =
        Pin<Box<dyn Stream<Item = Result<backend::Reply, Status>> + Send>>;
    type AudioTranscriptionStreamStream = AudioTranscriptionStreamStream;
    type AudioTranscriptionLiveStream = AudioTranscriptionLiveStream;
    type TTSStreamStream = TTSStreamStream;
    type AudioTransformStreamStream = AudioTransformStreamStream;
    type AudioToAudioStreamStream = AudioToAudioStreamStream;
    type FineTuneProgressStream = FineTuneProgressStream;
    type QuantizationProgressStream = QuantizationProgressStream;
    type ForwardStream = ForwardStream;

    async fn health(
        &self,
        _request: Request<backend::HealthMessage>,
    ) -> Result<Response<backend::Reply>, Status> {
        Ok(Response::new(backend::Reply {
            message: b"ok".to_vec(),
            ..Default::default()
        }))
    }

    async fn free(&self, _request: Request<backend::HealthMessage>) -> Result<Response<backend::Result>, Status> {
        let mut manager = self.engine_manager.lock().await;

        match manager.unload_model().await {
            Ok(()) => Ok(Response::new(backend::Result {
                success: true,
                message: "Model unloaded successfully".to_string(),
            })),
            Err(e) => Ok(Response::new(backend::Result {
                success: false,
                message: format!("Failed to unload model: {}", e),
            })),
        }
    }

    async fn predict(
        &self,
        request: Request<backend::PredictOptions>,
    ) -> Result<Response<backend::Reply>, Status> {
        let opts = request.into_inner();
        let mut manager = self.engine_manager.lock().await;

        // Check if there's an active engine
        if manager.get_active_engine().is_none() {
            return Err(Status::not_found("No model loaded. Call LoadModel first."));
        }

        // Verify model identity if provided
        if !opts.model_identity.is_empty() {
            if let Some(active) = manager.get_active_engine() {
                if active.model_name != opts.model_identity {
                    return Err(Status::invalid_argument(format!(
                        "Model identity mismatch: expected {}, got {}",
                        opts.model_identity, active.model_name
                    )));
                }
            }
        }

        // Build prompt from messages or raw prompt
        let _prompt_text = if !opts.messages.is_empty() {
            build_chat_prompt(&opts.messages)
        } else {
            build_simple_prompt(&opts.prompt)
        };

        // Build sampling parameters
        let sampling_keys = build_sampling_params(
            opts.temperature,
            opts.top_k,
            opts.top_p,
            opts.penalty,
            opts.seed,
            &opts.stop_prompts,
            &opts.grammar,
        );

        // Determine max new tokens
        let max_new = if opts.tokens > 0 {
            opts.tokens as u32
        } else {
            256 // default
        };

        // Track request timing
        let start = std::time::Instant::now();

        // Record request start
        manager.record_request_start();

        // Build command
        let (cmd, _is_batch) = self.build_command(max_new, &sampling_keys, &[]).await?;

        // Send command to engine
        manager.send_command(&cmd).await?;

        // Collect tokens
        let tokens = manager.collect_tokens(max_new).await?;

        // Record request end
        manager.record_request_end();

        // Record metrics
        let elapsed = start.elapsed();
        let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
        let mut metrics = self.metrics.lock().await;
        metrics.record_generation(0, 0, tokens.len() as i32, elapsed_ms);
        drop(metrics);

        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

        Ok(Response::new(backend::Reply {
            message: tokens
                .iter()
                .flat_map(|t| t.to_le_bytes().to_vec())
                .collect(),
            tokens: tokens.len() as i32,
            timing_prompt_processing: 0.0,
            timing_token_generation: elapsed_ms,
            ..Default::default()
        }))
    }

    async fn load_model(
        &self,
        request: Request<backend::ModelOptions>,
    ) -> Result<Response<backend::Result>, Status> {
        let opts = request.into_inner();
        let model_name = opts.model;

        if model_name.is_empty() {
            return Err(Status::invalid_argument("Model name is required".to_string()));
        }

        let mut manager = self.engine_manager.lock().await;

        match manager.load_model(&model_name).await {
            Ok(()) => Ok(Response::new(backend::Result {
                success: true,
                message: format!("Model '{}' loaded successfully", model_name),
            })),
            Err(e) => Ok(Response::new(backend::Result {
                success: false,
                message: format!("Failed to load model '{}': {}", model_name, e),
            })),
        }
    }

    async fn predict_stream(
        &self,
        request: Request<backend::PredictOptions>,
    ) -> Result<Response<Self::PredictStreamStream>, Status> {
        let opts = request.into_inner();
        let mut manager = self.engine_manager.lock().await;

        // Check if there's an active engine
        if manager.get_active_engine().is_none() {
            return Err(Status::not_found("No model loaded. Call LoadModel first."));
        }

        // Verify model identity if provided
        if !opts.model_identity.is_empty() {
            if let Some(active) = manager.get_active_engine() {
                if active.model_name != opts.model_identity {
                    return Err(Status::invalid_argument(format!(
                        "Model identity mismatch: expected {}, got {}",
                        opts.model_identity, active.model_name
                    )));
                }
            }
        }

        // Build sampling parameters
        let sampling_keys = build_sampling_params(
            opts.temperature,
            opts.top_k,
            opts.top_p,
            opts.penalty,
            opts.seed,
            &opts.stop_prompts,
            &opts.grammar,
        );

        // Determine max new tokens
        let max_new = if opts.tokens > 0 {
            opts.tokens as u32
        } else {
            256 // default
        };

        // Track request timing
        let start = std::time::Instant::now();

        // Record request start
        manager.record_request_start();

        // Build command
        let (cmd, _is_batch) = self.build_command(max_new, &sampling_keys, &[]).await?;

        // Send command to engine
        manager.send_command(&cmd).await?;

        // Collect tokens for streaming
        let tokens = manager.collect_tokens(max_new).await?;

        // Record request end
        manager.record_request_end();

        let prompt_processing_ms = start.elapsed().as_secs_f64() * 1000.0;

        // Release the lock before creating the stream
        drop(manager);

        // Create a stream that yields each token as a Reply
        let (tx, rx) = mpsc::channel(256);
        tokio::spawn(async move {
            for (i, token_id) in tokens.into_iter().enumerate() {
                let token_generation_ms = if i > 0 {
                    (start.elapsed().as_secs_f64() - prompt_processing_ms) * 1000.0
                } else {
                    0.0
                };

                let reply = backend::Reply {
                    message: token_id.to_le_bytes().to_vec(),
                    tokens: 1,
                    timing_prompt_processing: prompt_processing_ms,
                    timing_token_generation: token_generation_ms,
                    ..Default::default()
                };

                if tx.send(Ok(reply)).await.is_err() {
                    break;
                }
            }
        });

        let stream = ReceiverStream::new(rx);
        Ok(Response::new(Box::pin(stream)))
    }

    async fn embedding(
        &self,
        _request: Request<backend::PredictOptions>,
    ) -> Result<Response<backend::EmbeddingResult>, Status> {
        Err(Status::unimplemented("Embedding is not yet implemented"))
    }

    async fn generate_image(
        &self,
        _request: Request<backend::GenerateImageRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("GenerateImage is not yet implemented"))
    }

    async fn upscale_image(
        &self,
        _request: Request<backend::UpscaleImageRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("UpscaleImage is not yet implemented"))
    }

    async fn generate_video(
        &self,
        _request: Request<backend::GenerateVideoRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("GenerateVideo is not yet implemented"))
    }

    async fn generate3_d(
        &self,
        _request: Request<backend::Generate3DRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("Generate3D is not yet implemented"))
    }

    async fn animate3_d(
        &self,
        _request: Request<backend::Animate3DRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("Animate3D is not yet implemented"))
    }

    async fn audio_transcription(
        &self,
        _request: Request<backend::TranscriptRequest>,
    ) -> Result<Response<backend::TranscriptResult>, Status> {
        Err(Status::unimplemented("AudioTranscription is not yet implemented"))
    }

    async fn audio_transcription_stream(
        &self,
        _request: Request<backend::TranscriptRequest>,
    ) -> Result<Response<Self::AudioTranscriptionStreamStream>, Status> {
        Err(Status::unimplemented("AudioTranscriptionStream is not yet implemented"))
    }

    async fn audio_transcription_live(
        &self,
        _request: Request<Streaming<backend::TranscriptLiveRequest>>,
    ) -> Result<Response<Self::AudioTranscriptionLiveStream>, Status> {
        Err(Status::unimplemented("AudioTranscriptionLive is not yet implemented"))
    }

    async fn tts(&self, _request: Request<backend::TtsRequest>) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("TTS is not yet implemented"))
    }

    async fn tts_stream(
        &self,
        _request: Request<backend::TtsRequest>,
    ) -> Result<Response<Self::TTSStreamStream>, Status> {
        Err(Status::unimplemented("TTSStream is not yet implemented"))
    }

    async fn sound_generation(
        &self,
        _request: Request<backend::SoundGenerationRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("SoundGeneration is not yet implemented"))
    }

    async fn tokenize_string(
        &self,
        _request: Request<backend::PredictOptions>,
    ) -> Result<Response<backend::TokenizationResponse>, Status> {
        Err(Status::unimplemented("TokenizeString is not yet implemented"))
    }

    async fn detokenize(
        &self,
        _request: Request<backend::DetokenizeRequest>,
    ) -> Result<Response<backend::DetokenizeResponse>, Status> {
        Err(Status::unimplemented("Detokenize is not yet implemented"))
    }

    async fn status(
        &self,
        _request: Request<backend::HealthMessage>,
    ) -> Result<Response<backend::StatusResponse>, Status> {
        Err(Status::unimplemented("Status is not yet implemented"))
    }

    async fn detect(&self, _request: Request<backend::DetectOptions>) -> Result<Response<backend::DetectResponse>, Status> {
        Err(Status::unimplemented("Detect is not yet implemented"))
    }

    async fn sound_detection(
        &self,
        _request: Request<backend::SoundDetectionRequest>,
    ) -> Result<Response<backend::SoundDetectionResponse>, Status> {
        Err(Status::unimplemented("SoundDetection is not yet implemented"))
    }

    async fn depth(&self, _request: Request<backend::DepthRequest>) -> Result<Response<backend::DepthResponse>, Status> {
        Err(Status::unimplemented("Depth is not yet implemented"))
    }

    async fn face_verify(
        &self,
        _request: Request<backend::FaceVerifyRequest>,
    ) -> Result<Response<backend::FaceVerifyResponse>, Status> {
        Err(Status::unimplemented("FaceVerify is not yet implemented"))
    }

    async fn face_analyze(
        &self,
        _request: Request<backend::FaceAnalyzeRequest>,
    ) -> Result<Response<backend::FaceAnalyzeResponse>, Status> {
        Err(Status::unimplemented("FaceAnalyze is not yet implemented"))
    }

    async fn voice_verify(
        &self,
        _request: Request<backend::VoiceVerifyRequest>,
    ) -> Result<Response<backend::VoiceVerifyResponse>, Status> {
        Err(Status::unimplemented("VoiceVerify is not yet implemented"))
    }

    async fn voice_analyze(
        &self,
        _request: Request<backend::VoiceAnalyzeRequest>,
    ) -> Result<Response<backend::VoiceAnalyzeResponse>, Status> {
        Err(Status::unimplemented("VoiceAnalyze is not yet implemented"))
    }

    async fn voice_embed(
        &self,
        _request: Request<backend::VoiceEmbedRequest>,
    ) -> Result<Response<backend::VoiceEmbedResponse>, Status> {
        Err(Status::unimplemented("VoiceEmbed is not yet implemented"))
    }

    async fn stores_set(
        &self,
        _request: Request<backend::StoresSetOptions>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("StoresSet is not yet implemented"))
    }

    async fn stores_delete(
        &self,
        _request: Request<backend::StoresDeleteOptions>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("StoresDelete is not yet implemented"))
    }

    async fn stores_get(
        &self,
        _request: Request<backend::StoresGetOptions>,
    ) -> Result<Response<backend::StoresGetResult>, Status> {
        Err(Status::unimplemented("StoresGet is not yet implemented"))
    }

    async fn stores_find(
        &self,
        _request: Request<backend::StoresFindOptions>,
    ) -> Result<Response<backend::StoresFindResult>, Status> {
        Err(Status::unimplemented("StoresFind is not yet implemented"))
    }

    async fn rerank(&self, _request: Request<backend::RerankRequest>) -> Result<Response<backend::RerankResult>, Status> {
        Err(Status::unimplemented("Rerank is not yet implemented"))
    }

    async fn token_classify(
        &self,
        _request: Request<backend::TokenClassifyRequest>,
    ) -> Result<Response<backend::TokenClassifyResponse>, Status> {
        Err(Status::unimplemented("TokenClassify is not yet implemented"))
    }

    async fn score(&self, _request: Request<backend::ScoreRequest>) -> Result<Response<backend::ScoreResponse>, Status> {
        Err(Status::unimplemented("Score is not yet implemented"))
    }

    async fn get_metrics(
        &self,
        _request: Request<backend::MetricsRequest>,
    ) -> Result<Response<backend::MetricsResponse>, Status> {
        Err(Status::unimplemented("GetMetrics is not yet implemented"))
    }

    async fn vad(&self, _request: Request<backend::VadRequest>) -> Result<Response<backend::VadResponse>, Status> {
        Err(Status::unimplemented("VAD is not yet implemented"))
    }

    async fn diarize(
        &self,
        _request: Request<backend::DiarizeRequest>,
    ) -> Result<Response<backend::DiarizeResponse>, Status> {
        Err(Status::unimplemented("Diarize is not yet implemented"))
    }

    async fn audio_encode(
        &self,
        _request: Request<backend::AudioEncodeRequest>,
    ) -> Result<Response<backend::AudioEncodeResult>, Status> {
        Err(Status::unimplemented("AudioEncode is not yet implemented"))
    }

    async fn audio_decode(
        &self,
        _request: Request<backend::AudioDecodeRequest>,
    ) -> Result<Response<backend::AudioDecodeResult>, Status> {
        Err(Status::unimplemented("AudioDecode is not yet implemented"))
    }

    async fn audio_transform(
        &self,
        _request: Request<backend::AudioTransformRequest>,
    ) -> Result<Response<backend::AudioTransformResult>, Status> {
        Err(Status::unimplemented("AudioTransform is not yet implemented"))
    }

    async fn audio_transform_stream(
        &self,
        _request: Request<Streaming<backend::AudioTransformFrameRequest>>,
    ) -> Result<Response<Self::AudioTransformStreamStream>, Status> {
        Err(Status::unimplemented("AudioTransformStream is not yet implemented"))
    }

    async fn audio_to_audio_stream(
        &self,
        _request: Request<Streaming<backend::AudioToAudioRequest>>,
    ) -> Result<Response<Self::AudioToAudioStreamStream>, Status> {
        Err(Status::unimplemented("AudioToAudioStream is not yet implemented"))
    }

    async fn model_metadata(
        &self,
        _request: Request<backend::ModelOptions>,
    ) -> Result<Response<backend::ModelMetadataResponse>, Status> {
        Err(Status::unimplemented("ModelMetadata is not yet implemented"))
    }

    async fn start_fine_tune(
        &self,
        _request: Request<backend::FineTuneRequest>,
    ) -> Result<Response<backend::FineTuneJobResult>, Status> {
        Err(Status::unimplemented("StartFineTune is not yet implemented"))
    }

    async fn fine_tune_progress(
        &self,
        _request: Request<backend::FineTuneProgressRequest>,
    ) -> Result<Response<Self::FineTuneProgressStream>, Status> {
        Err(Status::unimplemented("FineTuneProgress is not yet implemented"))
    }

    async fn stop_fine_tune(
        &self,
        _request: Request<backend::FineTuneStopRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("StopFineTune is not yet implemented"))
    }

    async fn list_checkpoints(
        &self,
        _request: Request<backend::ListCheckpointsRequest>,
    ) -> Result<Response<backend::ListCheckpointsResponse>, Status> {
        Err(Status::unimplemented("ListCheckpoints is not yet implemented"))
    }

    async fn export_model(
        &self,
        _request: Request<backend::ExportModelRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("ExportModel is not yet implemented"))
    }

    async fn start_quantization(
        &self,
        _request: Request<backend::QuantizationRequest>,
    ) -> Result<Response<backend::QuantizationJobResult>, Status> {
        Err(Status::unimplemented("StartQuantization is not yet implemented"))
    }

    async fn quantization_progress(
        &self,
        _request: Request<backend::QuantizationProgressRequest>,
    ) -> Result<Response<Self::QuantizationProgressStream>, Status> {
        Err(Status::unimplemented("QuantizationProgress is not yet implemented"))
    }

    async fn stop_quantization(
        &self,
        _request: Request<backend::QuantizationStopRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        Err(Status::unimplemented("StopQuantization is not yet implemented"))
    }

    async fn forward(
        &self,
        _request: Request<Streaming<backend::ForwardRequest>>,
    ) -> Result<Response<Self::ForwardStream>, Status> {
        Err(Status::unimplemented("Forward is not yet implemented"))
    }
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::backend_server::Backend;
    use crate::config::{EngineType, ModelConfig, MultiModelConfig, ModelFamily, ToolCallFormat};
    use std::collections::HashMap;

    fn make_test_config() -> MultiModelConfig {
        MultiModelConfig {
            models: vec![
                ModelConfig {
                    model_name: "qwen3.8".to_string(),
                    engine_type: EngineType::Strata,
                    model_family: ModelFamily::Qwen4Exp,
                    exe: "/tmp/fake_exe".to_string(),
                    args: vec![],
                    tokenizer: None,
                    tool_call_format: ToolCallFormat::NativeXml,
                    chat_template: None,
                    stop_tokens: vec![],
                    parallel: 1,
                    vision: None,
                    cwd: None,
                    env: HashMap::new(),
                    lib_dirs: vec![],
                    backend: None,
                    log: None,
                },
                ModelConfig {
                    model_name: "qwen3.6".to_string(),
                    engine_type: EngineType::StrataPoly,
                    model_family: ModelFamily::Qwen35Moe,
                    exe: "/tmp/fake_exe".to_string(),
                    args: vec![],
                    tokenizer: None,
                    tool_call_format: ToolCallFormat::NativeXml,
                    chat_template: None,
                    stop_tokens: vec![],
                    parallel: 4,
                    vision: None,
                    cwd: None,
                    env: HashMap::new(),
                    lib_dirs: vec![],
                    backend: None,
                    log: None,
                },
            ],
            default_model: Some("qwen3.8".to_string()),
            max_switch_timeout: 300.0,
        }
    }

    #[test]
    fn service_creation() {
        let manager = EngineManager::new(make_test_config());
        let _service = BackendServiceImpl::new(manager);
        // Should not panic
    }

    #[tokio::test]
    async fn health_returns_ok() {
        let manager = EngineManager::new(make_test_config());
        let service = BackendServiceImpl::new(manager);

        let request = Request::new(backend::HealthMessage {});
        let result = service.health(request).await;

        assert!(result.is_ok());
        let response = result.unwrap();
        assert_eq!(response.into_inner().message, b"ok");
    }

    #[tokio::test]
    async fn load_model_requires_name() {
        let manager = EngineManager::new(make_test_config());
        let service = BackendServiceImpl::new(manager);

        // Empty model name should return error
        let request = Request::new(backend::ModelOptions {
            model: "".to_string(),
            ..Default::default()
        });
        let result = service.load_model(request).await;

        assert!(result.is_err());
    }

    #[tokio::test]
    async fn load_model_nonexistent() {
        let manager = EngineManager::new(make_test_config());
        let service = BackendServiceImpl::new(manager);

        let request = Request::new(backend::ModelOptions {
            model: "nonexistent".to_string(),
            ..Default::default()
        });
        let result = service.load_model(request).await;

        assert!(result.is_ok());
        let response = result.unwrap();
        assert!(!response.into_inner().success);
    }

    #[tokio::test]
    async fn predict_no_engine() {
        let manager = EngineManager::new(make_test_config());
        let service = BackendServiceImpl::new(manager);

        // No model loaded - predict should fail
        let request = Request::new(backend::PredictOptions {
            prompt: "Hello".to_string(),
            ..Default::default()
        });
        let result = service.predict(request).await;

        assert!(result.is_err());
    }

    #[tokio::test]
    async fn free_no_engine() {
        let manager = EngineManager::new(make_test_config());
        let service = BackendServiceImpl::new(manager);

        // No model loaded - free should succeed (no-op)
        let request = Request::new(backend::HealthMessage {});
        let result = service.free(request).await;

        assert!(result.is_ok());
        let response = result.unwrap();
        assert!(response.into_inner().success);
    }

    #[tokio::test]
    async fn predict_stream_no_engine() {
        let manager = EngineManager::new(make_test_config());
        let service = BackendServiceImpl::new(manager);

        // No model loaded - predict_stream should fail
        let request = Request::new(backend::PredictOptions {
            prompt: "Hello".to_string(),
            ..Default::default()
        });
        let result = service.predict_stream(request).await;

        assert!(result.is_err());
    }

    #[test]
    fn build_sampling_params_integration() {
        // Test that sampling params are built correctly
        let params = build_sampling_params(
            0.7,
            40,
            0.95,
            1.1,
            42,
            &["\\n".to_string()],
            "json",
        );
        assert!(!params.is_empty());
        assert!(params.contains("temperature=0.7"));
        assert!(params.contains("top_k=40"));
    }

    #[test]
    fn build_chat_prompt_integration() {
        let messages = vec![
            crate::backend::Message {
                role: "system".to_string(),
                content: "You are a helpful assistant".to_string(),
                ..Default::default()
            },
            crate::backend::Message {
                role: "user".to_string(),
                content: "What is Rust?".to_string(),
                ..Default::default()
            },
        ];
        let prompt = build_chat_prompt(&messages);
        assert!(prompt.contains("You are a helpful assistant"));
        assert!(prompt.contains("What is Rust?"));
        assert!(prompt.ends_with("<|assistant|>"));
    }

    #[test]
    fn build_simple_prompt_integration() {
        let prompt = build_simple_prompt("Hello world");
        assert_eq!(prompt, "Hello world\n<|assistant|>");
    }

    #[tokio::test]
    async fn engine_manager_active_requests() {
        let manager = EngineManager::new(make_test_config());
        assert_eq!(manager.active_requests(), 0);
        assert!(!manager.has_active_requests());

        let mut manager = manager;
        manager.record_request_start();
        assert_eq!(manager.active_requests(), 1);
        assert!(manager.has_active_requests());

        manager.record_request_end();
        assert_eq!(manager.active_requests(), 0);
    }
}
