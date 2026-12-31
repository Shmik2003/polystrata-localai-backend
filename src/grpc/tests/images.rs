//! Tests for image delivery: LocalAI's `PredictOptions.Images` → genai image
//! content parts → the OpenAI `image_url` wire format the engine server reads.
//!
//! LocalAI flattens every message's image parts into one ordered list of
//! base64 strings (`core/http/middleware/request.go` strips `data:` prefixes
//! on the OpenAI path; the Ollama-compatible path keeps full `data:` URIs).
//! The bridge must turn those entries into image content parts, or the LLM
//! never sees the pictures.

use base64::{engine::general_purpose::STANDARD, Engine as _};
use genai::chat::{ChatMessage, ChatRole, ContentPart};

use crate::backend;
use crate::grpc::helpers::{
    attach_images_to_last_user, build_chat_messages, image_entry_to_content_part, sniff_image_mime,
};

/// Magic-byte prefixes of the formats the engine's vision encoder reads.
const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";
const JPEG: &[u8] = b"\xff\xd8\xff\xe0";
const GIF: &[u8] = b"GIF89a";
const WEBP: &[u8] = b"RIFF\x24\x00\x00\x00WEBP";

fn b64(bytes: &[u8]) -> String {
    STANDARD.encode(bytes)
}

/// `(content_type, wire URL)` of a part, if it is an image part.
/// The wire URL is exactly what the engine's `image_url.url` receives.
fn image_part(part: &ContentPart) -> Option<(String, String)> {
    match part {
        ContentPart::Binary(binary) if binary.is_image() => {
            Some((binary.content_type.clone(), binary.clone().into_url()))
        }
        _ => None,
    }
}

// ============================================================================
// MIME sniffing from magic bytes
// ============================================================================

#[test]
fn sniff_image_mime_png() {
    assert_eq!(sniff_image_mime(PNG), Some("image/png"));
}

#[test]
fn sniff_image_mime_jpeg() {
    assert_eq!(sniff_image_mime(JPEG), Some("image/jpeg"));
}

#[test]
fn sniff_image_mime_gif() {
    assert_eq!(sniff_image_mime(GIF), Some("image/gif"));
}

#[test]
fn sniff_image_mime_webp() {
    assert_eq!(sniff_image_mime(WEBP), Some("image/webp"));
}

#[test]
fn sniff_image_mime_unknown_returns_none() {
    assert_eq!(sniff_image_mime(b"not an image at all"), None);
}

// ============================================================================
// Single image entry conversion
// ============================================================================

#[test]
fn image_entry_raw_base64_becomes_image_part() {
    let entry = b64(PNG);
    let part = image_entry_to_content_part(&entry).expect("valid PNG base64");
    let (mime, url) = image_part(&part).expect("image part");
    assert_eq!(mime, "image/png");
    assert_eq!(url, format!("data:image/png;base64,{entry}"));
}

#[test]
fn image_entry_data_uri_uses_header_mime() {
    let entry = format!("data:image/gif;base64,{}", b64(GIF));
    let part = image_entry_to_content_part(&entry).expect("valid data URI");
    let (mime, url) = image_part(&part).expect("image part");
    assert_eq!(mime, "image/gif");
    assert_eq!(url, entry);
}

#[test]
fn image_entry_data_uri_without_mime_sniffs_bytes() {
    let entry = format!("data:;base64,{}", b64(JPEG));
    let part = image_entry_to_content_part(&entry).expect("valid data URI");
    let (mime, _) = image_part(&part).expect("image part");
    assert_eq!(mime, "image/jpeg");
}

#[test]
fn image_entry_invalid_base64_returns_none() {
    assert!(image_entry_to_content_part("this is not base64 !!!").is_none());
}

#[test]
fn image_entry_empty_returns_none() {
    assert!(image_entry_to_content_part("").is_none());
    assert!(image_entry_to_content_part("   ").is_none());
    assert!(image_entry_to_content_part("data:,").is_none());
}

#[test]
fn image_entry_unknown_format_falls_back_to_jpeg() {
    // Valid base64, unrecognised magic: the engine sniffs the bytes itself
    // and ignores the data: URL's MIME label, so a default keeps the image
    // deliverable instead of dropping it silently.
    let entry = b64(b"\x00\x01\x02\x03\x04\x05\x06\x07");
    let part = image_entry_to_content_part(&entry).expect("fallback part");
    let (mime, _) = image_part(&part).expect("image part");
    assert_eq!(mime, "image/jpeg");
}

// ============================================================================
// Attachment to messages
// ============================================================================

#[test]
fn attach_images_appends_to_last_user_message() {
    let mut messages = vec![
        ChatMessage::system("be helpful"),
        ChatMessage::user("what is in this image?"),
    ];
    let attached = attach_images_to_last_user(&mut messages, &[b64(PNG)]);
    assert_eq!(attached, 1);
    assert_eq!(messages.len(), 2);
    let parts = messages[1].content.parts();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].as_text(), Some("what is in this image?"));
    assert!(image_part(&parts[1]).is_some());
}

#[test]
fn attach_images_creates_user_message_when_none_exists() {
    let mut messages = vec![ChatMessage::system("be helpful")];
    let attached = attach_images_to_last_user(&mut messages, &[b64(PNG)]);
    assert_eq!(attached, 1);
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[1].role, ChatRole::User);
    let parts = messages[1].content.parts();
    assert_eq!(parts.len(), 1);
    assert!(image_part(&parts[0]).is_some());
}

#[test]
fn attach_images_multiple_keep_order() {
    let mut messages = vec![ChatMessage::user("two images")];
    let attached = attach_images_to_last_user(&mut messages, &[b64(PNG), b64(JPEG)]);
    assert_eq!(attached, 2);
    let parts = messages[0].content.parts();
    assert_eq!(parts.len(), 3);
    let mimes: Vec<String> = parts
        .iter()
        .filter_map(image_part)
        .map(|(m, _)| m)
        .collect();
    assert_eq!(
        mimes,
        vec!["image/png".to_string(), "image/jpeg".to_string()]
    );
}

#[test]
fn attach_images_empty_is_noop() {
    let mut messages = vec![ChatMessage::user("text only")];
    let attached = attach_images_to_last_user(&mut messages, &[]);
    assert_eq!(attached, 0);
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].content.parts().len(), 1);
}

#[test]
fn attach_images_invalid_entries_skipped() {
    let mut messages = vec![ChatMessage::user("text")];
    let attached = attach_images_to_last_user(&mut messages, &["!!!".to_string()]);
    assert_eq!(attached, 0);
    assert_eq!(messages[0].content.parts().len(), 1);
}

// ============================================================================
// build_chat_messages end-to-end (the reported bug surface: images from
// PredictOptions.Images never reached the engine)
// ============================================================================

#[test]
fn build_chat_messages_attaches_images_to_last_user_message() {
    let opts = backend::PredictOptions {
        messages: vec![
            backend::Message {
                role: "system".to_string(),
                content: "be helpful".to_string(),
                ..Default::default()
            },
            backend::Message {
                role: "user".to_string(),
                content: "what is in this image?".to_string(),
                ..Default::default()
            },
        ],
        images: vec![b64(PNG)],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 2);
    let parts = messages[1].content.parts();
    assert_eq!(parts.len(), 2);
    let (mime, url) = image_part(&parts[1]).expect("image part attached");
    assert_eq!(mime, "image/png");
    assert!(url.starts_with("data:image/png;base64,"));
}

#[test]
fn build_chat_messages_prompt_only_with_images() {
    let opts = backend::PredictOptions {
        prompt: "what is this?".to_string(),
        images: vec![b64(JPEG)],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, ChatRole::User);
    let parts = messages[0].content.parts();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].as_text(), Some("what is this?"));
    assert!(image_part(&parts[1]).is_some());
}

#[test]
fn build_chat_messages_images_without_any_message() {
    let opts = backend::PredictOptions {
        images: vec![b64(PNG)],
        ..Default::default()
    };
    let messages = build_chat_messages(&opts, "test-model");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, ChatRole::User);
    assert_eq!(messages[0].content.parts().len(), 1);
    assert!(image_part(&messages[0].content.parts()[0]).is_some());
}
