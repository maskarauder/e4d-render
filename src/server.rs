use anyhow::{Context, Result};
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Multipart, Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tracing::{debug, error, info, warn};

use crate::config::{RequestRenderOverrides, ServiceConfig};
use crate::discord::{AttachmentFile, DiscordClient};
use crate::local_watch::LocalClipMatcher;
use crate::queue::{create_local_queue, EnqueueError, JobQueueSender, RenderJob};
use crate::worker::WorkerPool;
use crate::TrimMode;

const MAX_MULTIPART_FIELDS: usize = 32;

pub struct AppState {
    pub cfg: Arc<ServiceConfig>,
    pub queue: JobQueueSender,
    pub discord: Arc<DiscordClient>,
    pub local_watcher: Option<Arc<LocalClipMatcher>>,
    /// Caps concurrent background passthrough / local-watch / fallback tasks so bursts
    /// holding screenshots & payloads cannot bypass `max_queue` and exhaust memory.
    pub bg_semaphore: Arc<Semaphore>,
}

impl AppState {
    pub fn new(
        cfg: Arc<ServiceConfig>,
        queue: JobQueueSender,
        discord: Arc<DiscordClient>,
        local_watcher: Option<Arc<LocalClipMatcher>>,
    ) -> Self {
        let max_bg = cfg.worker.max_queue.saturating_mul(2).max(16);
        Self {
            cfg,
            queue,
            discord,
            local_watcher,
            bg_semaphore: Arc::new(Semaphore::new(max_bg)),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
pub struct WebhookQuery {
    pub thread_id: Option<String>,
    pub camera: Option<String>,
    pub res: Option<String>,
    pub resolution: Option<String>,
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub fps: Option<u32>,
    pub duration: Option<f64>,
    pub max_duration_s: Option<f64>,
    pub trim_mode: Option<TrimMode>,
    pub yaw: Option<f32>,
    pub pitch: Option<f32>,
    pub distance: Option<f32>,
    pub orbit_speed: Option<f32>,
    pub hud: Option<String>,
    pub audio: Option<String>,
    pub voice: Option<String>,
    pub mic: Option<String>,
    pub thumbnail: Option<String>,
    pub embertide_link: Option<String>,
    /// Set `?watch=0` on a local relay URL to bypass local `3d-recorder` clip auto-pairing.
    pub watch: Option<String>,
}

impl WebhookQuery {
    fn to_overrides(&self) -> RequestRenderOverrides {
        let show_hud = self.hud.as_deref().and_then(parse_bool_flag);
        let enable_audio = self.audio.as_deref().and_then(parse_bool_flag);
        let include_voice = self
            .voice
            .as_deref()
            .or(self.mic.as_deref())
            .and_then(parse_bool_flag);
        let thumbnail_from_screenshot = self.thumbnail.as_deref().and_then(parse_bool_flag);
        let include_embertide_link = self.embertide_link.as_deref().and_then(parse_bool_flag);
        RequestRenderOverrides {
            resolution: self.res.clone().or_else(|| self.resolution.clone()),
            width: self.width,
            height: self.height,
            fps: self.fps,
            max_duration_s: self.duration.or(self.max_duration_s),
            trim_mode: self.trim_mode,
            camera: self.camera.clone(),
            yaw_deg: self.yaw,
            pitch_deg: self.pitch,
            distance_tiles: self.distance,
            orbit_deg_per_sec: self.orbit_speed,
            show_hud,
            enable_audio,
            include_voice,
            thumbnail_from_screenshot,
            include_embertide_link,
        }
    }
}

fn parse_bool_flag(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn merge_overrides(
    base: RequestRenderOverrides,
    overlay: RequestRenderOverrides,
) -> RequestRenderOverrides {
    RequestRenderOverrides {
        resolution: overlay.resolution.or(base.resolution),
        width: overlay.width.or(base.width),
        height: overlay.height.or(base.height),
        fps: overlay.fps.or(base.fps),
        max_duration_s: overlay.max_duration_s.or(base.max_duration_s),
        trim_mode: overlay.trim_mode.or(base.trim_mode),
        camera: overlay.camera.or(base.camera),
        yaw_deg: overlay.yaw_deg.or(base.yaw_deg),
        pitch_deg: overlay.pitch_deg.or(base.pitch_deg),
        distance_tiles: overlay.distance_tiles.or(base.distance_tiles),
        orbit_deg_per_sec: overlay.orbit_deg_per_sec.or(base.orbit_deg_per_sec),
        show_hud: overlay.show_hud.or(base.show_hud),
        enable_audio: overlay.enable_audio.or(base.enable_audio),
        include_voice: overlay.include_voice.or(base.include_voice),
        thumbnail_from_screenshot: overlay
            .thumbnail_from_screenshot
            .or(base.thumbnail_from_screenshot),
        include_embertide_link: overlay
            .include_embertide_link
            .or(base.include_embertide_link),
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let max_body = state.cfg.worker.max_upload_bytes;
    Router::new()
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/v1/dink/:token", post(handle_dink_webhook))
        .route("/v1/webhook/:token", post(handle_dink_webhook))
        .layer(DefaultBodyLimit::max(max_body))
        .with_state(state)
}

async fn healthz() -> impl IntoResponse {
    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "version": env!("CARGO_PKG_VERSION"),
        })),
    )
}

async fn readyz(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let snap = state.queue.metrics().snapshot();
    let ready = snap.accepting && snap.queue_depth < snap.queue_capacity;
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (status, Json(snap))
}

async fn handle_dink_webhook(
    State(state): State<Arc<AppState>>,
    AxumPath(token): AxumPath<String>,
    Query(query): Query<WebhookQuery>,
    headers: HeaderMap,
    request: axum::extract::Request,
) -> Response {
    let route = match state.cfg.authenticate_route(&token) {
        Some(r) => r.clone(),
        None => {
            return (
                StatusCode::UNAUTHORIZED,
                Json(json!({ "error": "unauthorized" })),
            )
                .into_response();
        }
    };

    let content_type = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let (payload_json, screenshot, voice_audio, e4d_bytes, e4d_filename) =
        if content_type.starts_with("multipart/form-data") {
            let multipart = match Multipart::from_request(request, &state).await {
                Ok(m) => m,
                Err(err) => {
                    debug!(error = %err, "rejected invalid multipart request");
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({ "error": "invalid multipart request" })),
                    )
                        .into_response();
                }
            };
            match parse_dink_multipart(multipart, &state.cfg).await {
                Ok(parsed) => parsed,
                Err((status, msg)) => {
                    return (status, Json(json!({ "error": msg }))).into_response();
                }
            }
        } else if content_type.starts_with("application/json") || content_type.is_empty() {
            let body_bytes = match axum::body::to_bytes(request.into_body(), 1024 * 1024).await {
                Ok(b) => b,
                Err(err) => {
                    debug!(error = %err, "rejected oversized or unreadable JSON body");
                    return (
                        StatusCode::PAYLOAD_TOO_LARGE,
                        Json(json!({ "error": "JSON body too large or unreadable" })),
                    )
                        .into_response();
                }
            };
            let text = match String::from_utf8(body_bytes.to_vec()) {
                Ok(t) => t,
                Err(_) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({ "error": "JSON payload must be valid UTF-8" })),
                    )
                        .into_response();
                }
            };
            if !text.trim().is_empty() && serde_json::from_str::<Value>(&text).is_err() {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": "malformed JSON payload" })),
                )
                    .into_response();
            }
            (Some(text), None, None, None, None)
        } else {
            return (
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                Json(json!({ "error": "expected multipart/form-data or application/json" })),
            )
                .into_response();
        };

    // Extract optional per-request render overrides embedded in `payload_json.e4d_render`
    // and layer query string overrides on top.
    let json_overrides = payload_json
        .as_deref()
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .and_then(|v| v.get("e4d_render").cloned())
        .and_then(|v| serde_json::from_value::<RequestRenderOverrides>(v).ok())
        .unwrap_or_default();
    let overrides = merge_overrides(json_overrides, query.to_overrides());

    let job_id = RenderJob::generate_id();

    // Case 1: Normal Dink notification without an `.e4d` attachment.
    // If local `3d-recorder` folder watching is enabled (and not disabled via `?watch=0`),
    // wait briefly in the background for a matching local `.e4d` clip before falling back
    // to normal passthrough delivery.
    let Some(e4d_bytes) = e4d_bytes else {
        if payload_json.is_none() && screenshot.is_none() {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": "request contained neither payload_json nor attachments" })),
            )
                .into_response();
        }

        let watch_enabled = query
            .watch
            .as_deref()
            .and_then(parse_bool_flag)
            .unwrap_or(true);
        if watch_enabled {
            if let Some(watcher) = state.local_watcher.clone() {
                let Ok(permit) = state.bg_semaphore.clone().try_acquire_owned() else {
                    warn!(job_id = %job_id, route_id = %route.id, "background relay task limit reached");
                    return (
                        StatusCode::TOO_MANY_REQUESTS,
                        [("retry-after", "5")],
                        Json(json!({ "error": "too many concurrent pending webhooks" })),
                    )
                        .into_response();
                };
                let cfg = Arc::clone(&state.cfg);
                let discord = Arc::clone(&state.discord);
                let queue = state.queue.clone();
                let route_bg = route.clone();
                let thread_id = query.thread_id.clone();
                let job_id_bg = job_id.clone();

                tokio::spawn(async move {
                    let _permit = permit;
                    if let Some((clip_path, paired_e4d)) = watcher
                        .wait_for_matching_clip(payload_json.as_deref())
                        .await
                    {
                        info!(
                            job_id = %job_id_bg,
                            route_id = %route_bg.id,
                            clip = %clip_path.display(),
                            bytes = paired_e4d.len(),
                            "auto-paired local 3d-recorder clip with Dink webhook"
                        );
                        let paired_filename = clip_path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .map(|s| s.to_string());
                        let job = RenderJob {
                            job_id: job_id_bg.clone(),
                            route_id: route_bg.id.clone(),
                            discord_webhook_url: route_bg.discord_webhook_url.clone(),
                            thread_id,
                            payload_json,
                            screenshot,
                            voice_audio,
                            e4d_bytes: paired_e4d,
                            e4d_filename: paired_filename,
                            overrides,
                        };
                        match queue.try_enqueue(job) {
                            Ok(()) => {
                                info!(job_id = %job_id_bg, route_id = %route_bg.id, "enqueued auto-paired .e4d render job");
                            }
                            Err(EnqueueError::Full(dropped_job))
                            | Err(EnqueueError::Closed(dropped_job)) => {
                                let effective = cfg
                                    .resolve_job_settings(&route_bg, &dropped_job.overrides);
                                warn!(
                                    job_id = %dropped_job.job_id,
                                    route_id = %route_bg.id,
                                    fallback = effective.fallback_to_screenshot,
                                    "render queue full or closing after local clip pairing"
                                );
                                if effective.fallback_to_screenshot
                                    && (dropped_job.screenshot.is_some()
                                        || dropped_job.payload_json.is_some())
                                {
                                    if let Err(err) = discord
                                        .post_passthrough(
                                            &dropped_job.discord_webhook_url,
                                            dropped_job.thread_id.as_deref(),
                                            dropped_job.payload_json.as_deref(),
                                            dropped_job.screenshot,
                                        )
                                        .await
                                    {
                                        error!(
                                            job_id = %dropped_job.job_id,
                                            route_id = %dropped_job.route_id,
                                            error = %err,
                                            "queue-full fallback delivery failed"
                                        );
                                    } else {
                                        queue.metrics().on_fallback_only();
                                    }
                                }
                            }
                        }
                        return;
                    }

                    debug!(
                        job_id = %job_id_bg,
                        route_id = %route_bg.id,
                        "no matching local .e4d clip found; forwarding original Dink webhook"
                    );
                    match discord
                        .post_passthrough(
                            &route_bg.discord_webhook_url,
                            thread_id.as_deref(),
                            payload_json.as_deref(),
                            screenshot,
                        )
                        .await
                    {
                        Ok(()) => {
                            queue.metrics().on_passthrough();
                            info!(job_id = %job_id_bg, route_id = %route_bg.id, "passthrough Dink webhook delivered");
                        }
                        Err(err) => {
                            error!(job_id = %job_id_bg, route_id = %route_bg.id, error = %err, "passthrough Dink delivery failed");
                        }
                    }
                });

                return (
                    StatusCode::ACCEPTED,
                    Json(json!({
                        "status": "pairing_local_clip",
                        "job_id": job_id,
                    })),
                )
                    .into_response();
            }
        }

        let Ok(permit) = state.bg_semaphore.clone().try_acquire_owned() else {
            warn!(job_id = %job_id, route_id = %route.id, "background relay task limit reached");
            return (
                StatusCode::TOO_MANY_REQUESTS,
                [("retry-after", "5")],
                Json(json!({ "error": "too many concurrent pending webhooks" })),
            )
                .into_response();
        };
        let discord = Arc::clone(&state.discord);
        let queue = state.queue.clone();
        let route_id = route.id.clone();
        let webhook_url = route.discord_webhook_url.clone();
        let thread_id = query.thread_id.clone();
        let job_id_bg = job_id.clone();

        tokio::spawn(async move {
            let _permit = permit;
            match discord
                .post_passthrough(
                    &webhook_url,
                    thread_id.as_deref(),
                    payload_json.as_deref(),
                    screenshot,
                )
                .await
            {
                Ok(()) => {
                    queue.metrics().on_passthrough();
                    info!(job_id = %job_id_bg, route_id = %route_id, "passthrough Dink webhook delivered");
                }
                Err(err) => {
                    error!(job_id = %job_id_bg, route_id = %route_id, error = %err, "passthrough Dink delivery failed");
                }
            }
        });

        return (
            StatusCode::ACCEPTED,
            Json(json!({
                "status": "passthrough",
                "job_id": job_id,
            })),
        )
            .into_response();
    };

    // Case 2: `.e4d` replay attached -> enqueue async render job!
    let job = RenderJob {
        job_id: job_id.clone(),
        route_id: route.id.clone(),
        discord_webhook_url: route.discord_webhook_url.clone(),
        thread_id: query.thread_id.clone(),
        payload_json,
        screenshot,
        voice_audio,
        e4d_bytes,
        e4d_filename,
        overrides,
    };

    match state.queue.try_enqueue(job) {
        Ok(()) => {
            info!(job_id = %job_id, route_id = %route.id, "enqueued .e4d render job");
            (
                StatusCode::ACCEPTED,
                Json(json!({
                    "status": "queued",
                    "job_id": job_id,
                })),
            )
                .into_response()
        }
        Err(EnqueueError::Full(dropped_job)) => {
            let effective = state
                .cfg
                .resolve_job_settings(&route, &dropped_job.overrides);
            warn!(
                job_id = %dropped_job.job_id,
                route_id = %route.id,
                fallback = effective.fallback_to_screenshot,
                "render queue full"
            );
            if effective.fallback_to_screenshot
                && (dropped_job.screenshot.is_some() || dropped_job.payload_json.is_some())
            {
                if let Ok(permit) = state.bg_semaphore.clone().try_acquire_owned() {
                    let discord = Arc::clone(&state.discord);
                    let queue = state.queue.clone();
                    tokio::spawn(async move {
                        let _permit = permit;
                        if let Err(err) = discord
                            .post_passthrough(
                                &dropped_job.discord_webhook_url,
                                dropped_job.thread_id.as_deref(),
                                dropped_job.payload_json.as_deref(),
                                dropped_job.screenshot,
                            )
                            .await
                        {
                            error!(
                                job_id = %dropped_job.job_id,
                                route_id = %dropped_job.route_id,
                                error = %err,
                                "queue-full fallback delivery failed"
                            );
                        } else {
                            queue.metrics().on_fallback_only();
                        }
                    });
                    return (
                        StatusCode::ACCEPTED,
                        Json(json!({
                            "status": "fallback_forwarded",
                            "reason": "queue_full",
                            "job_id": job_id,
                        })),
                    )
                        .into_response();
                }
            }
            (
                StatusCode::TOO_MANY_REQUESTS,
                [("retry-after", "10")],
                Json(json!({ "error": "render queue full" })),
            )
                .into_response()
        }
        Err(EnqueueError::Closed(_)) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "service shutting down" })),
        )
            .into_response(),
    }
}

use axum::extract::FromRequest;

async fn parse_dink_multipart(
    mut multipart: Multipart,
    cfg: &ServiceConfig,
) -> Result<
    (
        Option<String>,
        Option<AttachmentFile>,
        Option<AttachmentFile>,
        Option<Vec<u8>>,
        Option<String>,
    ),
    (StatusCode, String),
> {
    let mut payload_json: Option<String> = None;
    let mut screenshot: Option<AttachmentFile> = None;
    let mut voice_audio: Option<AttachmentFile> = None;
    let mut e4d_bytes: Option<Vec<u8>> = None;
    let mut e4d_filename: Option<String> = None;

    let mut field_count = 0usize;
    while let Some(field) = multipart.next_field().await.map_err(|_| {
        (
            StatusCode::BAD_REQUEST,
            "error reading multipart field".to_string(),
        )
    })? {
        field_count += 1;
        if field_count > MAX_MULTIPART_FIELDS {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("multipart request exceeds {} fields limit", MAX_MULTIPART_FIELDS),
            ));
        }
        let name = field.name().unwrap_or("").to_ascii_lowercase();
        let file_name = field.file_name().map(|s| s.to_string());
        let content_type = field
            .content_type()
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();

        if name == "payload_json" || name == "payload" {
            let bytes = field.bytes().await.map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    format!("error reading payload_json: {}", e),
                )
            })?;
            if bytes.len() > 512 * 1024 {
                return Err((
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "payload_json exceeds 512 KiB limit".into(),
                ));
            }
            let text = String::from_utf8(bytes.to_vec()).map_err(|_| {
                (
                    StatusCode::BAD_REQUEST,
                    "payload_json must be valid UTF-8".into(),
                )
            })?;
            if serde_json::from_str::<Value>(&text).is_err() {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "payload_json is not valid JSON".into(),
                ));
            }
            payload_json = Some(text);
            continue;
        }

        let bytes: Bytes = field.bytes().await.map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                format!("error reading multipart attachment: {}", e),
            )
        })?;
        if bytes.is_empty() {
            continue;
        }

        let fname_lower = file_name
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase();

        let looks_like_e4d = fname_lower.ends_with(".e4d")
            || fname_lower.ends_with(".embertide")
            || matches!(
                name.as_str(),
                "e4d" | "replay" | "clip" | "recording" | "e4d_file"
            )
            || content_type.contains("embertide")
            || content_type.contains("e4d")
            || (!content_type.starts_with("image/")
                && !looks_like_image_ext(&fname_lower)
                && bytes.len() >= 2
                && bytes[0] == 0x1f
                && bytes[1] == 0x8b);

        if looks_like_e4d {
            if bytes.len() > cfg.worker.max_e4d_compressed_bytes {
                return Err((
                    StatusCode::PAYLOAD_TOO_LARGE,
                    format!(
                        ".e4d attachment ({} bytes) exceeds limit of {} bytes",
                        bytes.len(),
                        cfg.worker.max_e4d_compressed_bytes
                    ),
                ));
            }
            e4d_bytes = Some(bytes.to_vec());
            e4d_filename = file_name;
            continue;
        }

        let looks_like_voice = matches!(
            name.as_str(),
            "voice" | "voice_audio" | "mic" | "audio" | "commentary"
        ) || content_type.starts_with("audio/")
            || looks_like_audio_ext(&fname_lower);

        if looks_like_voice && voice_audio.is_none() {
            if bytes.len() > cfg.worker.max_voice_bytes {
                return Err((
                    StatusCode::PAYLOAD_TOO_LARGE,
                    format!(
                        "voice attachment ({} bytes) exceeds limit of {} bytes",
                        bytes.len(),
                        cfg.worker.max_voice_bytes
                    ),
                ));
            }
            let ct = if content_type.starts_with("audio/") {
                content_type
            } else if fname_lower.ends_with(".wav") {
                "audio/wav".into()
            } else if fname_lower.ends_with(".mp3") {
                "audio/mpeg".into()
            } else if fname_lower.ends_with(".m4a") {
                "audio/mp4".into()
            } else {
                "audio/ogg".into()
            };
            voice_audio = Some(AttachmentFile {
                filename: file_name.unwrap_or_else(|| "voice.ogg".into()),
                content_type: ct,
                bytes: bytes.to_vec(),
            });
            continue;
        }

        let looks_like_image = content_type.starts_with("image/")
            || looks_like_image_ext(&fname_lower)
            || is_image_magic(&bytes);

        if looks_like_image && screenshot.is_none() {
            if bytes.len() > cfg.worker.max_screenshot_bytes {
                return Err((
                    StatusCode::PAYLOAD_TOO_LARGE,
                    format!(
                        "screenshot attachment ({} bytes) exceeds limit of {} bytes",
                        bytes.len(),
                        cfg.worker.max_screenshot_bytes
                    ),
                ));
            }
            let ct = if content_type.starts_with("image/") {
                content_type
            } else if fname_lower.ends_with(".jpg") || fname_lower.ends_with(".jpeg") {
                "image/jpeg".into()
            } else if fname_lower.ends_with(".webp") {
                "image/webp".into()
            } else {
                "image/png".into()
            };
            screenshot = Some(AttachmentFile {
                filename: file_name.unwrap_or_else(|| "screenshot.png".into()),
                content_type: ct,
                bytes: bytes.to_vec(),
            });
        }
    }

    Ok((payload_json, screenshot, voice_audio, e4d_bytes, e4d_filename))
}

fn looks_like_audio_ext(fname_lower: &str) -> bool {
    fname_lower.ends_with(".ogg")
        || fname_lower.ends_with(".opus")
        || fname_lower.ends_with(".wav")
        || fname_lower.ends_with(".mp3")
        || fname_lower.ends_with(".m4a")
        || fname_lower.ends_with(".aac")
        || fname_lower.ends_with(".webm")
}

fn looks_like_image_ext(fname_lower: &str) -> bool {
    fname_lower.ends_with(".png")
        || fname_lower.ends_with(".jpg")
        || fname_lower.ends_with(".jpeg")
        || fname_lower.ends_with(".webp")
        || fname_lower.ends_with(".gif")
}

fn is_image_magic(bytes: &[u8]) -> bool {
    if bytes.len() >= 8 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
        return true;
    }
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        return true;
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return true;
    }
    false
}

/// Curated loopback fallback ports spread 10,000 apart so a single Windows Hyper-V / WSL2 / WinNAT
/// 100-port excluded range around `8092` is jumped over on the first attempt before falling back
/// to an OS-assigned ephemeral port (`:0`).
const FALLBACK_PORTS: &[u16] = &[
    18092, 28092, 38092, 48092, 8093, 8094, 8095, 8096, 8097, 8098, 8099, 19092, 29092, 39092,
];

fn is_port_unavailable_error(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::AddrInUse | std::io::ErrorKind::PermissionDenied
    ) || matches!(err.raw_os_error(), Some(10013) | Some(10048))
}

/// Bind a nonblocking TCP listener on `preferred`, falling back to alternative stable ports and
/// finally an OS-assigned ephemeral port (`:0`) when `preferred` is blocked by an existing process
/// (`AddrInUse` / Windows `10048`) or a Windows Hyper-V/WSL2/Docker excluded port reservation
/// (`PermissionDenied` / Windows `10013`).
///
/// Returns `(listener, actual_local_addr, initial_bind_error_if_fallback_used)`.
pub fn bind_listener_with_fallback(
    preferred: SocketAddr,
) -> Result<(std::net::TcpListener, SocketAddr, Option<std::io::Error>)> {
    match std::net::TcpListener::bind(preferred) {
        Ok(listener) => {
            listener
                .set_nonblocking(true)
                .context("setting TCP listener nonblocking")?;
            let actual = listener
                .local_addr()
                .context("reading bound HTTP listener address")?;
            Ok((listener, actual, None))
        }
        Err(first_err) => {
            if !is_port_unavailable_error(&first_err) {
                return Err(first_err)
                    .with_context(|| format!("binding HTTP listener on {}", preferred));
            }

            let ip = preferred.ip();
            for &port in FALLBACK_PORTS {
                if port == preferred.port() {
                    continue;
                }
                let candidate = SocketAddr::new(ip, port);
                if let Ok(listener) = std::net::TcpListener::bind(candidate) {
                    listener
                        .set_nonblocking(true)
                        .context("setting fallback TCP listener nonblocking")?;
                    let actual = listener
                        .local_addr()
                        .context("reading fallback HTTP listener address")?;
                    return Ok((listener, actual, Some(first_err)));
                }
            }

            // Final fallback: let the OS choose an unreserved ephemeral port (`:0`).
            let ephemeral = SocketAddr::new(ip, 0);
            let listener = std::net::TcpListener::bind(ephemeral).with_context(|| {
                format!(
                    "binding HTTP listener on {} failed ({}); fallback ephemeral bind on {} also failed",
                    preferred, first_err, ephemeral
                )
            })?;
            listener
                .set_nonblocking(true)
                .context("setting ephemeral TCP listener nonblocking")?;
            let actual = listener
                .local_addr()
                .context("reading ephemeral HTTP listener address")?;
            Ok((listener, actual, Some(first_err)))
        }
    }
}

/// Run the HTTP webhook relay + local worker pool until `SIGINT` / `SIGTERM`.
pub async fn run_server(cfg: ServiceConfig) -> Result<()> {
    cfg.validate()?;
    let addr: SocketAddr = cfg
        .listen
        .parse()
        .with_context(|| format!("parsing listen address '{}'", cfg.listen))?;
    let std_listener = std::net::TcpListener::bind(addr).map_err(|err| {
        if is_port_unavailable_error(&err) {
            anyhow::anyhow!(
                "binding HTTP listener on {}: {} (if on Windows, this port may be in use or reserved by Hyper-V/WSL2/Docker — run `e4d-render quickstart` for automatic port fallback or change \"listen\" in config.json)",
                addr,
                err
            )
        } else {
            anyhow::anyhow!("binding HTTP listener on {}: {}", addr, err)
        }
    })?;
    std_listener
        .set_nonblocking(true)
        .context("setting TCP listener nonblocking")?;
    run_server_with_listener(cfg, std_listener).await
}

/// Run the HTTP webhook relay + local worker pool on an already-bound nonblocking `TcpListener`.
pub async fn run_server_with_listener(
    cfg: ServiceConfig,
    std_listener: std::net::TcpListener,
) -> Result<()> {
    cfg.validate()?;
    if cfg.worker.low_priority {
        let ok = crate::platform::apply_low_process_priority();
        info!(
            applied = ok,
            "desktop safety mode: requested low OS process priority"
        );
    }
    let listener = TcpListener::from_std(std_listener)
        .context("adopting bound HTTP TCP listener into Tokio")?;
    let actual_addr = listener
        .local_addr()
        .context("reading bound HTTP listener local address")?;

    let cfg = Arc::new(cfg);
    let (queue_tx, queue_rx) = create_local_queue(cfg.worker.max_queue);
    let discord = Arc::new(DiscordClient::new()?);
    let local_watcher = LocalClipMatcher::from_config(
        &cfg.local_watch,
        cfg.worker.max_e4d_compressed_bytes,
        cfg.worker.max_e4d_decompressed_bytes,
    )
    .map(Arc::new);
    let workers = WorkerPool::spawn(Arc::clone(&cfg), queue_rx, Arc::clone(&discord));

    let state = Arc::new(AppState::new(
        Arc::clone(&cfg),
        queue_tx.clone(),
        discord,
        local_watcher.clone(),
    ));
    let app = build_router(state);

    info!(
        listen = %actual_addr,
        routes = cfg.routes.len(),
        concurrency = cfg.worker.concurrency,
        max_queue = cfg.worker.max_queue,
        render_threads = cfg.worker.render_threads,
        low_priority = cfg.worker.low_priority,
        trim_heavy_caches = cfg.worker.trim_heavy_caches_after_job,
        local_watch_dir = local_watcher.as_ref().map(|w| w.dir().display().to_string()),
        default_res = format!("{}x{}@{}fps", cfg.defaults.width, cfg.defaults.height, cfg.defaults.fps),
        "e4d-render webhook relay listening"
    );

    let queue_for_shutdown = queue_tx.clone();
    drop(queue_tx);
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            info!("shutdown signal received; stopping new requests and draining active jobs");
            queue_for_shutdown.close();
        })
        .await
        .context("axum server exited with error")?;

    workers.shutdown(Duration::from_secs(30)).await;
    info!("e4d-render shutdown complete");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
