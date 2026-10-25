//! Backend trait implementation: thin dispatchers to standalone functions.

use tonic::{async_trait, Request, Response, Status, Streaming};

use super::prediction::{free_impl, health_impl, load_model_impl, predict_impl};
use super::scoring::{embedding_impl, rerank_impl};
use super::scoring_extra::{get_metrics_impl, model_metadata_impl, score_impl};
use super::streaming::{
    predict_stream_impl, AudioToAudioStreamStream, AudioTranscriptionLiveStream,
    AudioTranscriptionStreamStream, AudioTransformStreamStream, FineTuneProgressStream,
    ForwardStream, PredictStreamStreamReal, QuantizationProgressStream, TTSStreamStream,
};
use super::unimplemented::{
    animate3_d_impl, audio_transcription_impl, audio_transcription_live_impl,
    audio_transcription_stream_impl, detokenize_impl, generate3_d_impl, generate_image_impl,
    generate_video_impl, sound_generation_impl, status_impl, tokenize_string_impl, tts_impl,
    tts_stream_impl, upscale_image_impl,
};
use super::unimplemented_extra::{
    audio_decode_impl, audio_encode_impl, audio_to_audio_stream_impl, audio_transform_impl,
    audio_transform_stream_impl, depth_impl, detect_impl, diarize_impl, export_model_impl,
    face_analyze_impl, face_verify_impl, fine_tune_progress_impl, forward_impl,
    list_checkpoints_impl, quantization_progress_impl, sound_detection_impl, start_fine_tune_impl,
    start_quantization_impl, stop_fine_tune_impl, stop_quantization_impl, stores_delete_impl,
    stores_find_impl, stores_get_impl, stores_set_impl, token_classify_impl, vad_impl,
    voice_analyze_impl, voice_embed_impl, voice_verify_impl,
};
use super::BackendServiceImpl;
use crate::backend;
use crate::backend::backend_server::Backend;

#[async_trait]
impl Backend for BackendServiceImpl {
    type PredictStreamStream = PredictStreamStreamReal;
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
        r: Request<backend::HealthMessage>,
    ) -> Result<Response<backend::Reply>, Status> {
        health_impl(self, r).await
    }
    async fn free(
        &self,
        r: Request<backend::HealthMessage>,
    ) -> Result<Response<backend::Result>, Status> {
        free_impl(self, r).await
    }
    async fn predict(
        &self,
        r: Request<backend::PredictOptions>,
    ) -> Result<Response<backend::Reply>, Status> {
        predict_impl(self, r).await
    }
    async fn load_model(
        &self,
        r: Request<backend::ModelOptions>,
    ) -> Result<Response<backend::Result>, Status> {
        load_model_impl(self, r).await
    }
    async fn predict_stream(
        &self,
        r: Request<backend::PredictOptions>,
    ) -> Result<Response<Self::PredictStreamStream>, Status> {
        predict_stream_impl(self, r).await
    }
    async fn embedding(
        &self,
        r: Request<backend::PredictOptions>,
    ) -> Result<Response<backend::EmbeddingResult>, Status> {
        embedding_impl(self, r).await
    }
    async fn rerank(
        &self,
        r: Request<backend::RerankRequest>,
    ) -> Result<Response<backend::RerankResult>, Status> {
        rerank_impl(self, r).await
    }
    async fn score(
        &self,
        r: Request<backend::ScoreRequest>,
    ) -> Result<Response<backend::ScoreResponse>, Status> {
        score_impl(self, r).await
    }
    async fn get_metrics(
        &self,
        r: Request<backend::MetricsRequest>,
    ) -> Result<Response<backend::MetricsResponse>, Status> {
        get_metrics_impl(self, r).await
    }
    async fn model_metadata(
        &self,
        r: Request<backend::ModelOptions>,
    ) -> Result<Response<backend::ModelMetadataResponse>, Status> {
        model_metadata_impl(self, r).await
    }
    async fn generate_image(
        &self,
        r: Request<backend::GenerateImageRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        generate_image_impl(r).await
    }
    async fn upscale_image(
        &self,
        r: Request<backend::UpscaleImageRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        upscale_image_impl(r).await
    }
    async fn generate_video(
        &self,
        r: Request<backend::GenerateVideoRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        generate_video_impl(r).await
    }
    async fn generate3_d(
        &self,
        r: Request<backend::Generate3DRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        generate3_d_impl(r).await
    }
    async fn animate3_d(
        &self,
        r: Request<backend::Animate3DRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        animate3_d_impl(r).await
    }
    async fn audio_transcription(
        &self,
        r: Request<backend::TranscriptRequest>,
    ) -> Result<Response<backend::TranscriptResult>, Status> {
        audio_transcription_impl(r).await
    }
    async fn audio_transcription_stream(
        &self,
        r: Request<backend::TranscriptRequest>,
    ) -> Result<Response<Self::AudioTranscriptionStreamStream>, Status> {
        audio_transcription_stream_impl(r).await
    }
    async fn audio_transcription_live(
        &self,
        r: Request<Streaming<backend::TranscriptLiveRequest>>,
    ) -> Result<Response<Self::AudioTranscriptionLiveStream>, Status> {
        audio_transcription_live_impl(r).await
    }
    async fn tts(
        &self,
        r: Request<backend::TtsRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        tts_impl(r).await
    }
    async fn tts_stream(
        &self,
        r: Request<backend::TtsRequest>,
    ) -> Result<Response<Self::TTSStreamStream>, Status> {
        tts_stream_impl(r).await
    }
    async fn sound_generation(
        &self,
        r: Request<backend::SoundGenerationRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        sound_generation_impl(r).await
    }
    async fn tokenize_string(
        &self,
        r: Request<backend::PredictOptions>,
    ) -> Result<Response<backend::TokenizationResponse>, Status> {
        tokenize_string_impl(r).await
    }
    async fn detokenize(
        &self,
        r: Request<backend::DetokenizeRequest>,
    ) -> Result<Response<backend::DetokenizeResponse>, Status> {
        detokenize_impl(r).await
    }
    async fn status(
        &self,
        r: Request<backend::HealthMessage>,
    ) -> Result<Response<backend::StatusResponse>, Status> {
        status_impl(r).await
    }
    async fn detect(
        &self,
        r: Request<backend::DetectOptions>,
    ) -> Result<Response<backend::DetectResponse>, Status> {
        detect_impl(r).await
    }
    async fn sound_detection(
        &self,
        r: Request<backend::SoundDetectionRequest>,
    ) -> Result<Response<backend::SoundDetectionResponse>, Status> {
        sound_detection_impl(r).await
    }
    async fn depth(
        &self,
        r: Request<backend::DepthRequest>,
    ) -> Result<Response<backend::DepthResponse>, Status> {
        depth_impl(r).await
    }
    async fn face_verify(
        &self,
        r: Request<backend::FaceVerifyRequest>,
    ) -> Result<Response<backend::FaceVerifyResponse>, Status> {
        face_verify_impl(r).await
    }
    async fn face_analyze(
        &self,
        r: Request<backend::FaceAnalyzeRequest>,
    ) -> Result<Response<backend::FaceAnalyzeResponse>, Status> {
        face_analyze_impl(r).await
    }
    async fn voice_verify(
        &self,
        r: Request<backend::VoiceVerifyRequest>,
    ) -> Result<Response<backend::VoiceVerifyResponse>, Status> {
        voice_verify_impl(r).await
    }
    async fn voice_analyze(
        &self,
        r: Request<backend::VoiceAnalyzeRequest>,
    ) -> Result<Response<backend::VoiceAnalyzeResponse>, Status> {
        voice_analyze_impl(r).await
    }
    async fn voice_embed(
        &self,
        r: Request<backend::VoiceEmbedRequest>,
    ) -> Result<Response<backend::VoiceEmbedResponse>, Status> {
        voice_embed_impl(r).await
    }
    async fn stores_set(
        &self,
        r: Request<backend::StoresSetOptions>,
    ) -> Result<Response<backend::Result>, Status> {
        stores_set_impl(r).await
    }
    async fn stores_delete(
        &self,
        r: Request<backend::StoresDeleteOptions>,
    ) -> Result<Response<backend::Result>, Status> {
        stores_delete_impl(r).await
    }
    async fn stores_get(
        &self,
        r: Request<backend::StoresGetOptions>,
    ) -> Result<Response<backend::StoresGetResult>, Status> {
        stores_get_impl(r).await
    }
    async fn stores_find(
        &self,
        r: Request<backend::StoresFindOptions>,
    ) -> Result<Response<backend::StoresFindResult>, Status> {
        stores_find_impl(r).await
    }
    async fn token_classify(
        &self,
        r: Request<backend::TokenClassifyRequest>,
    ) -> Result<Response<backend::TokenClassifyResponse>, Status> {
        token_classify_impl(r).await
    }
    async fn vad(
        &self,
        r: Request<backend::VadRequest>,
    ) -> Result<Response<backend::VadResponse>, Status> {
        vad_impl(r).await
    }
    async fn diarize(
        &self,
        r: Request<backend::DiarizeRequest>,
    ) -> Result<Response<backend::DiarizeResponse>, Status> {
        diarize_impl(r).await
    }
    async fn audio_encode(
        &self,
        r: Request<backend::AudioEncodeRequest>,
    ) -> Result<Response<backend::AudioEncodeResult>, Status> {
        audio_encode_impl(r).await
    }
    async fn audio_decode(
        &self,
        r: Request<backend::AudioDecodeRequest>,
    ) -> Result<Response<backend::AudioDecodeResult>, Status> {
        audio_decode_impl(r).await
    }
    async fn audio_transform(
        &self,
        r: Request<backend::AudioTransformRequest>,
    ) -> Result<Response<backend::AudioTransformResult>, Status> {
        audio_transform_impl(r).await
    }
    async fn audio_transform_stream(
        &self,
        r: Request<Streaming<backend::AudioTransformFrameRequest>>,
    ) -> Result<Response<Self::AudioTransformStreamStream>, Status> {
        audio_transform_stream_impl(r).await
    }
    async fn audio_to_audio_stream(
        &self,
        r: Request<Streaming<backend::AudioToAudioRequest>>,
    ) -> Result<Response<Self::AudioToAudioStreamStream>, Status> {
        audio_to_audio_stream_impl(r).await
    }
    async fn start_fine_tune(
        &self,
        r: Request<backend::FineTuneRequest>,
    ) -> Result<Response<backend::FineTuneJobResult>, Status> {
        start_fine_tune_impl(r).await
    }
    async fn fine_tune_progress(
        &self,
        r: Request<backend::FineTuneProgressRequest>,
    ) -> Result<Response<Self::FineTuneProgressStream>, Status> {
        fine_tune_progress_impl(r).await
    }
    async fn stop_fine_tune(
        &self,
        r: Request<backend::FineTuneStopRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        stop_fine_tune_impl(r).await
    }
    async fn list_checkpoints(
        &self,
        r: Request<backend::ListCheckpointsRequest>,
    ) -> Result<Response<backend::ListCheckpointsResponse>, Status> {
        list_checkpoints_impl(r).await
    }
    async fn export_model(
        &self,
        r: Request<backend::ExportModelRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        export_model_impl(r).await
    }
    async fn start_quantization(
        &self,
        r: Request<backend::QuantizationRequest>,
    ) -> Result<Response<backend::QuantizationJobResult>, Status> {
        start_quantization_impl(r).await
    }
    async fn quantization_progress(
        &self,
        r: Request<backend::QuantizationProgressRequest>,
    ) -> Result<Response<Self::QuantizationProgressStream>, Status> {
        quantization_progress_impl(r).await
    }
    async fn stop_quantization(
        &self,
        r: Request<backend::QuantizationStopRequest>,
    ) -> Result<Response<backend::Result>, Status> {
        stop_quantization_impl(r).await
    }
    async fn forward(
        &self,
        r: Request<Streaming<backend::ForwardRequest>>,
    ) -> Result<Response<Self::ForwardStream>, Status> {
        forward_impl(r).await
    }
}
