//! Image delivery: LocalAI's `PredictOptions.Images` → genai image content
//! parts.
//!
//! LocalAI flattens every message's image content into one ordered list of
//! base64 strings (`PredictOptions.Images`, field 42): raw base64 on the
//! OpenAI path (the request middleware strips `data:` prefixes), `data:` URIs
//! on the Ollama-compatible path. The engine server (`serve/server.py`) reads
//! OpenAI `image_url` parts — `{"type": "image_url", "image_url": {"url":
//! "data:<mime>;base64,<payload>"}}` — from user/tool/assistant messages.
//! These helpers convert the flat list into such parts and attach them to
//! the last user message, so images reach the LLM.

use base64::{engine::general_purpose::STANDARD, Engine as _};
use genai::chat::{ChatMessage, ChatRole, ContentPart, MessageContent};
use tracing::warn;

/// MIME label used when magic-byte sniffing fails but the payload is valid
/// base64. The engine decodes images by sniffing the bytes themselves and
/// ignores the data: URL's MIME label, so a default keeps unknown-but-valid
/// images deliverable instead of dropping them silently.
const FALLBACK_MIME: &str = "image/jpeg";

/// Sniff an image MIME type from magic bytes.
///
/// Covers the formats the engine's vision encoder reads: PNG, JPEG, GIF,
/// WebP and BMP. Returns `None` for unrecognised or too-short input.
#[must_use]
pub fn sniff_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some("image/png")
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12
        && bytes.starts_with(b"RIFF")
        && bytes.get(8..12) == Some(&b"WEBP"[..])
    {
        Some("image/webp")
    } else if bytes.starts_with(b"BM") {
        Some("image/bmp")
    } else {
        None
    }
}

/// Convert one `PredictOptions.Images` entry into an image content part.
///
/// Entries are raw base64 (LocalAI's OpenAI path strips `data:` prefixes) or
/// `data:<mime>;base64,<payload>` URIs (Ollama-compatible path). The MIME
/// label comes from the data: header when present, else from magic-byte
/// sniffing, else [`FALLBACK_MIME`]. Returns `None` — with a warning — for
/// empty entries and payloads that are not valid base64: the engine
/// base64-decodes data: URLs itself, so such a payload could not be read
/// there either.
#[must_use]
pub fn image_entry_to_content_part(entry: &str) -> Option<ContentPart> {
    let entry = entry.trim();
    if entry.is_empty() {
        return None;
    }

    // data: URI → (MIME hint from the header, payload after the comma).
    // Raw base64 → no hint, the whole string is the payload.
    let (mime_hint, payload) = match entry.strip_prefix("data:") {
        Some(rest) => {
            let (header, payload) = rest.split_once(',')?;
            let mime = header.split(';').next().unwrap_or("").trim();
            (if mime.is_empty() { None } else { Some(mime) }, payload)
        }
        None => (None, entry),
    };

    if payload.is_empty() {
        warn!("image entry has an empty base64 payload, skipping");
        return None;
    }

    // Decode once for MIME sniffing; the original string goes to the engine
    // unchanged (genai serialises it back into a data: URL).
    let bytes = STANDARD.decode(payload).ok();
    let mime = bytes
        .as_deref()
        .and_then(sniff_image_mime)
        .map(str::to_string)
        .or_else(|| mime_hint.map(str::to_string))
        .or_else(|| {
            if bytes.is_some() {
                warn!("image entry has an unrecognised format, labelling it {FALLBACK_MIME}");
                Some(FALLBACK_MIME.to_string())
            } else {
                warn!("image entry is not valid base64, skipping");
                None
            }
        })?;

    Some(ContentPart::from_binary_base64(mime, payload, None))
}

/// Attach image parts from `PredictOptions.Images` to the last user message.
///
/// LocalAI's list is flat and ordered, with no per-message ownership, so the
/// last user message is the attachment point: it keeps the images in the most
/// recent context, and the engine server reads `image_url` parts from any
/// non-system message. When no user message exists, a new one carrying just
/// the images is appended. Returns the number of parts attached.
#[must_use]
pub fn attach_images_to_last_user(messages: &mut Vec<ChatMessage>, images: &[String]) -> usize {
    if images.is_empty() {
        return 0;
    }

    let parts: Vec<ContentPart> = images
        .iter()
        .filter_map(|entry| image_entry_to_content_part(entry))
        .collect();
    let attached = parts.len();
    if attached == 0 {
        return 0;
    }

    match messages.iter().rposition(|m| m.role == ChatRole::User) {
        Some(idx) => {
            for part in parts {
                messages[idx].content.push(part);
            }
        }
        None => messages.push(ChatMessage::user(MessageContent::from_parts(parts))),
    }
    attached
}
