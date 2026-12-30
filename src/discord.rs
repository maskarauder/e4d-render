use anyhow::{bail, Context, Result};
use reqwest::multipart::{Form, Part};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use url::Url;

use crate::config::hash_token_hex;

#[derive(Debug, Clone)]
pub struct AttachmentFile {
    pub filename: String,
    pub content_type: String,
    pub bytes: Vec<u8>,
}

const MAX_RATE_LIMIT_ENTRIES: usize = 256;

/// Async Discord webhook delivery client with per-webhook 429 rate-limit pacing and retry logic.
/// Never follows redirects and never logs raw webhook URLs.
pub struct DiscordClient {
    http: reqwest::Client,
    rate_limits: Mutex<HashMap<String, Instant>>,
}

impl DiscordClient {
    pub fn new() -> Result<Self> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(60))
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(concat!("e4d-render/", env!("CARGO_PKG_VERSION")))
            .build()
            .context("building reqwest Discord HTTP client")?;
        Ok(Self {
            http,
            rate_limits: Mutex::new(HashMap::new()),
        })
    }

    /// Post a Dink payload upgraded with a rendered MP4 attachment, optional Embertide 3D
    /// web-viewer link, and optional original PNG screenshot.
    pub async fn post_video(
        &self,
        webhook_url: &str,
        thread_id: Option<&str>,
        payload_json: Option<&str>,
        mp4: AttachmentFile,
        kept_screenshot: Option<AttachmentFile>,
        embertide_url: Option<&str>,
    ) -> Result<()> {
        let target_url = append_thread_id(webhook_url, thread_id);
        let prepared = prepare_video_payload(payload_json, kept_screenshot.is_some(), embertide_url);
        let payload_str = serde_json::to_string(&prepared)?;

        self.send_with_retry(&target_url, || {
            let video_part = Part::bytes(mp4.bytes.clone())
                .file_name(mp4.filename.clone())
                .mime_str(&mp4.content_type)?;
            let mut form = Form::new()
                .text("payload_json", payload_str.clone())
                .part("files[0]", video_part);
            if let Some(ref img) = kept_screenshot {
                let img_part = Part::bytes(img.bytes.clone())
                    .file_name(img.filename.clone())
                    .mime_str(&img.content_type)?;
                form = form.part("files[1]", img_part);
            }
            Ok(PostBody::Multipart(form))
        })
        .await
    }

    /// Forward an unmodified Dink JSON or multipart (JSON + screenshot) webhook to Discord.
    /// Used both for normal non-`.e4d` Dink notifications and graceful fallback on render error.
    pub async fn post_passthrough(
        &self,
        webhook_url: &str,
        thread_id: Option<&str>,
        payload_json: Option<&str>,
        screenshot: Option<AttachmentFile>,
    ) -> Result<()> {
        let target_url = append_thread_id(webhook_url, thread_id);
        let cleaned = strip_internal_fields(payload_json);
        let payload_str = serde_json::to_string(&cleaned)?;

        self.send_with_retry(&target_url, || match screenshot {
            Some(ref img) => {
                let img_part = Part::bytes(img.bytes.clone())
                    .file_name(img.filename.clone())
                    .mime_str(&img.content_type)?;
                let form = Form::new()
                    .text("payload_json", payload_str.clone())
                    .part("file", img_part);
                Ok(PostBody::Multipart(form))
            }
            None => Ok(PostBody::Json(payload_str.clone())),
        })
        .await
    }

    async fn send_with_retry<F>(&self, target_url: &str, make_body: F) -> Result<()>
    where
        F: Fn() -> Result<PostBody>,
    {
        let bucket_key = hash_token_hex(target_url);
        let max_attempts = 3usize;

        for attempt in 0..max_attempts {
            let wait_dur = {
                let now = Instant::now();
                let mut map = self
                    .rate_limits
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let wait = map
                    .get(&bucket_key)
                    .and_then(|until| until.checked_duration_since(now));
                if wait.is_none() {
                    map.remove(&bucket_key);
                }
                wait
            };
            if let Some(d) = wait_dur {
                tokio::time::sleep(d.min(Duration::from_secs(30))).await;
            }

            let req = match make_body()? {
                PostBody::Multipart(form) => self.http.post(target_url).multipart(form),
                PostBody::Json(body) => self
                    .http
                    .post(target_url)
                    .header(reqwest::header::CONTENT_TYPE, "application/json")
                    .body(body),
            };

            match req.send().await {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        return Ok(());
                    }
                    let retry_after_hdr = resp
                        .headers()
                        .get("retry-after")
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.parse::<f64>().ok());
                    let body_text = resp.text().await.unwrap_or_default();

                    if status.as_u16() == 429 && attempt + 1 < max_attempts {
                        let retry_after_body = serde_json::from_str::<Value>(&body_text)
                            .ok()
                            .and_then(|v| v.get("retry_after").and_then(|r| r.as_f64()));
                        let secs = retry_after_hdr
                            .or(retry_after_body)
                            .unwrap_or(2.0)
                            .clamp(0.25, 30.0);
                        let delay = Duration::from_secs_f64(secs);
                        {
                            let now = Instant::now();
                            let mut map = self
                                .rate_limits
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            // Prune expired buckets so long-running relays never leak memory.
                            map.retain(|_, until| *until > now);
                            if map.len() >= MAX_RATE_LIMIT_ENTRIES {
                                if let Some(oldest_key) = map
                                    .iter()
                                    .min_by_key(|(_, until)| **until)
                                    .map(|(k, _)| k.clone())
                                {
                                    map.remove(&oldest_key);
                                }
                            }
                            map.insert(bucket_key.clone(), now + delay);
                        }
                        tokio::time::sleep(delay).await;
                        continue;
                    }

                    if status.is_server_error() && attempt + 1 < max_attempts {
                        let delay = Duration::from_secs(1u64 << attempt);
                        tokio::time::sleep(delay).await;
                        continue;
                    }

                    let snippet: String = body_text.chars().take(240).collect();
                    bail!("Discord webhook returned HTTP {}: {}", status.as_u16(), snippet);
                }
                Err(e) => {
                    if attempt + 1 < max_attempts {
                        let delay = Duration::from_secs(1u64 << attempt);
                        tokio::time::sleep(delay).await;
                        continue;
                    }
                    return Err(e).context("sending webhook request to Discord");
                }
            }
        }
        bail!("exhausted Discord webhook retry attempts")
    }
}

enum PostBody {
    Multipart(Form),
    Json(String),
}

/// Remove internal relay keys (like `e4d_render`) from incoming Dink JSON before sending to Discord.
pub fn strip_internal_fields(payload_json: Option<&str>) -> Value {
    let mut val = payload_json
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .unwrap_or_else(|| json!({}));
    if let Some(obj) = val.as_object_mut() {
        obj.remove("e4d_render");
    }
    val
}

/// Transform a Dink `payload_json` so Discord renders Dink's rich embed alongside our attached MP4.
/// - When `keep_screenshot` is false, removes dangling `attachment://...` embed image links because
///   Dink's PNG is used as Frame 0 of the MP4 rather than a separate attachment.
/// - When `embertide_url` is present, links the embed title (if unset) and adds a clickable
///   `[Watch in 3D on Embertide]` field.
pub fn prepare_video_payload(
    payload_json: Option<&str>,
    keep_screenshot: bool,
    embertide_url: Option<&str>,
) -> Value {
    let mut val = strip_internal_fields(payload_json);
    if !keep_screenshot {
        if let Some(embeds) = val.get_mut("embeds").and_then(|e| e.as_array_mut()) {
            for embed in embeds {
                if let Some(obj) = embed.as_object_mut() {
                    let is_attachment_img = obj
                        .get("image")
                        .and_then(|img| img.get("url"))
                        .and_then(|u| u.as_str())
                        .map(|u| u.starts_with("attachment://"))
                        .unwrap_or(false);
                    if is_attachment_img {
                        obj.remove("image");
                    }
                }
            }
        }
    }

    let link_value = embertide_url.map(|url| format!("[Watch in 3D on Embertide]({})", url));

    if let Some(field_val) = link_value {
        let mut injected_into_embed = false;
        if let Some(embeds) = val.get_mut("embeds").and_then(|e| e.as_array_mut()) {
            if let Some(first) = embeds.first_mut().and_then(|e| e.as_object_mut()) {
                if let Some(url) = embertide_url {
                    if !first.contains_key("url") {
                        first.insert("url".into(), Value::String(url.to_string()));
                    }
                }
                let fields = first
                    .entry("fields")
                    .or_insert_with(|| Value::Array(Vec::new()));
                if let Some(arr) = fields.as_array_mut() {
                    if arr.len() < 25 {
                        arr.push(json!({
                            "name": "3D Replay",
                            "value": field_val,
                            "inline": false
                        }));
                    }
                }
                injected_into_embed = true;
            }
        }
        if !injected_into_embed {
            if let Some(obj) = val.as_object_mut() {
                let existing = obj
                    .get("content")
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .trim();
                let new_content = if existing.is_empty() {
                    field_val
                } else {
                    format!("{}\n{}", existing, field_val)
                };
                obj.insert("content".into(), Value::String(new_content));
            }
        }
    }

    val
}

/// Safely append an optional Discord `thread_id` (digits only) if not already present in the target URL.
pub fn append_thread_id(base_webhook_url: &str, thread_id: Option<&str>) -> String {
    let Some(tid) = thread_id else {
        return base_webhook_url.to_string();
    };
    if tid.is_empty() || tid.len() > 25 || !tid.bytes().all(|b| b.is_ascii_digit()) {
        return base_webhook_url.to_string();
    }
    let Ok(mut parsed) = Url::parse(base_webhook_url) else {
        return base_webhook_url.to_string();
    };
    let has_tid = parsed.query_pairs().any(|(k, _)| k == "thread_id");
    if !has_tid {
        parsed.query_pairs_mut().append_pair("thread_id", tid);
    }
    parsed.to_string()
}

/// Sanitize an outgoing MP4 filename based on the recording's clip title or player name.
pub fn build_mp4_filename(player_name: &str, clip_reason: Option<&str>) -> String {
    format!("{}.mp4", build_clip_stem(player_name, clip_reason))
}

fn build_clip_stem(player_name: &str, clip_reason: Option<&str>) -> String {
    let mut raw = String::new();
    if !player_name.trim().is_empty() {
        raw.push_str(player_name.trim());
    } else {
        raw.push_str("replay");
    }
    if let Some(reason) = clip_reason {
        if !reason.trim().is_empty() {
            raw.push('_');
            raw.push_str(reason.trim());
        }
    }
    let sanitized: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    let trimmed = sanitized.trim_matches('_');
    if trimmed.is_empty() {
        "replay".to_string()
    } else {
        trimmed.to_string()
    }
}
