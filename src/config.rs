use anyhow::{anyhow, bail, Context, Result};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use subtle::ConstantTimeEq;
use url::Url;

use crate::graphics::GraphicsConfig;
use crate::scene::{CameraConfig, CameraMode};
use crate::{resolve_resolution_preset, RenderOptions, TrimMode};

pub const CONFIG_VERSION: u32 = 1;

const ALLOWED_DISCORD_HOSTS: &[&str] = &[
    "discord.com",
    "discordapp.com",
    "ptb.discord.com",
    "canary.discord.com",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServiceConfig {
    pub version: u32,
    /// Loopback bind address when deployed behind Caddy / Cloudflare / ALB.
    pub listen: String,
    /// Directory for cached OpenRS2 JS5 groups.
    pub cache_dir: String,
    /// Maximum OpenRS2 disk cache size in bytes (0 = unlimited).
    pub cache_max_bytes: u64,
    /// Path or binary name for ffmpeg.
    pub ffmpeg_bin: String,
    /// Worker concurrency, queue capacity, and upload/decompression guardrails.
    pub worker: WorkerLimits,
    /// Default rendering profile applied to all routes unless overridden.
    pub defaults: RouteRenderDefaults,
    /// Optional local RuneLite `3d-recorder` clip folder auto-pairing (for running on the same PC as RuneLite).
    pub local_watch: LocalWatchConfig,
    /// Opt-in/opt-out preference for auto-starting on OS login (`Some(true)` = enabled, `Some(false)` = opted out).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub autostart: Option<bool>,
    /// Auto-update to the latest signed GitHub Release on application restart (`None` / `Some(true)` = enabled, `Some(false)` = disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_update: Option<bool>,
    /// Optional RuneLite GPU / 117 HD visual rendering settings (day/night cycle, seasonal themes, atmospheric lighting & fog).
    #[serde(default)]
    pub graphics: GraphicsConfig,
    /// Allow non-Discord loopback upstream URLs (only for local testing; keep false in production).
    pub allow_insecure_upstream: bool,
    /// Configured webhook routes (token stored only as SHA-256 hash).
    pub routes: Vec<RouteConfig>,
}

impl Default for ServiceConfig {
    fn default() -> Self {
        Self {
            version: CONFIG_VERSION,
            listen: "127.0.0.1:8092".into(),
            cache_dir: "/var/lib/e4d-render/cache".into(),
            cache_max_bytes: 2 * 1024 * 1024 * 1024, // 2 GiB
            ffmpeg_bin: "ffmpeg".into(),
            worker: WorkerLimits::default(),
            defaults: RouteRenderDefaults::default(),
            local_watch: LocalWatchConfig::default(),
            autostart: None,
            auto_update: None,
            graphics: GraphicsConfig::default(),
            allow_insecure_upstream: false,
            routes: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalWatchConfig {
    /// Directory where RuneLite's `3d-recorder` (Embertide) saves `.e4d` clips
    /// (e.g. `~/.runelite/plugin-data/3d-recorder`). `None` disables local auto-pairing.
    pub dir: Option<String>,
    /// Maximum seconds to wait after a stock Dink webhook arrives for Embertide to finish
    /// its post-trigger tail (`clipAfter`, default 5s) and flush the `.e4d` clip.
    pub wait_secs: u64,
    /// Fallback lookback window (seconds before the webhook arrived) for unclaimed clips.
    pub lookback_secs: u64,
    /// Only auto-pair filenames containing `-clip-` (avoids matching continuous session files).
    pub clips_only: bool,
}

impl Default for LocalWatchConfig {
    fn default() -> Self {
        Self {
            dir: None,
            wait_secs: 10,
            lookback_secs: 12,
            clips_only: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WorkerLimits {
    /// Simultaneous render jobs (1 on a shared VPS; scale horizontally via workers).
    pub concurrency: usize,
    /// Bounded FIFO queue depth before spilling to fallback / HTTP 429.
    pub max_queue: usize,
    /// CPU threads per render job (rayon + ffmpeg). Matches systemd CPUQuota=200%.
    pub render_threads: usize,
    /// Hard per-job render timeout in seconds.
    pub render_timeout_secs: u64,
    /// Maximum OSRS cache revisions kept decoded in RAM simultaneously.
    pub max_in_memory_revisions: usize,
    /// Maximum total HTTP request body size (bytes).
    pub max_upload_bytes: usize,
    /// Maximum compressed .e4d attachment size (bytes).
    pub max_e4d_compressed_bytes: usize,
    /// Maximum decompressed .e4d NDJSON stream size (bytes) — gzip bomb protection.
    pub max_e4d_decompressed_bytes: u64,
    /// Maximum fallback screenshot size (bytes).
    pub max_screenshot_bytes: usize,
    /// Maximum optional voice/mic audio sidecar attachment size (bytes).
    pub max_voice_bytes: usize,
    /// Soft MP4 attachment ceiling before adaptive re-encode / fallback (Discord webhook limit = 10 MiB).
    pub max_discord_bytes: u64,
    /// Lower OS CPU priority (`BELOW_NORMAL` on Windows, `nice +15` on Unix) so rendering never starves RuneLite or sibling services.
    pub low_priority: bool,
    /// Evict heavy decoded models, animation frames, sprites, and sound buffers from RAM after each job (keeps config tables warm).
    pub trim_heavy_caches_after_job: bool,
}

impl Default for WorkerLimits {
    fn default() -> Self {
        Self {
            concurrency: 1,
            max_queue: 16,
            render_threads: 2,
            render_timeout_secs: 120,
            max_in_memory_revisions: 2,
            max_upload_bytes: 15 * 1024 * 1024,
            max_e4d_compressed_bytes: 5 * 1024 * 1024,
            max_e4d_decompressed_bytes: 32 * 1024 * 1024,
            max_screenshot_bytes: 8 * 1024 * 1024,
            max_voice_bytes: 4 * 1024 * 1024,
            max_discord_bytes: 9_961_472, // 9.5 MiB
            low_priority: true,
            trim_heavy_caches_after_job: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RouteRenderDefaults {
    pub width: usize,
    pub height: usize,
    pub fps: u32,
    pub max_duration_s: f64,
    pub trim_mode: TrimMode,
    pub camera: String,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub distance_tiles: f32,
    pub orbit_deg_per_sec: f32,
    pub crf: u8,
    pub preset: String,
    pub show_hud: bool,
    pub enable_audio: bool,
    /// Mix recorded `osrs.microphone` voice chunks into the rendered audio when present.
    pub include_voice: bool,
    /// Prepend Dink's attached screenshot as Frame 0 so Discord shows it as the MP4 poster thumbnail.
    pub thumbnail_from_screenshot: bool,
    /// Look up `clip-links.json` in `local_watch.dir` and inject the public Embertide 3D viewer link into the embed.
    pub include_embertide_link: bool,
    /// If true, keep Dink's original screenshot inside the embed in addition to attaching the MP4.
    pub keep_screenshot: bool,
    /// If true, forward Dink's original screenshot when rendering fails or the queue is saturated.
    pub fallback_to_screenshot: bool,
}

impl Default for RouteRenderDefaults {
    fn default() -> Self {
        Self {
            width: 960,
            height: 540,
            fps: 30,
            max_duration_s: 30.0,
            trim_mode: TrimMode::Tail,
            camera: "recorded".into(),
            yaw_deg: 215.0,
            pitch_deg: 36.0,
            distance_tiles: 13.0,
            orbit_deg_per_sec: 12.0,
            crf: 20,
            preset: "veryfast".into(),
            show_hud: true,
            enable_audio: true,
            include_voice: true,
            thumbnail_from_screenshot: true,
            include_embertide_link: true,
            keep_screenshot: false,
            fallback_to_screenshot: true,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouteRenderOverrides {
    pub resolution: Option<String>,
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub fps: Option<u32>,
    pub max_duration_s: Option<f64>,
    pub trim_mode: Option<TrimMode>,
    pub camera: Option<String>,
    pub yaw_deg: Option<f32>,
    pub pitch_deg: Option<f32>,
    pub distance_tiles: Option<f32>,
    pub orbit_deg_per_sec: Option<f32>,
    pub crf: Option<u8>,
    pub preset: Option<String>,
    pub show_hud: Option<bool>,
    pub enable_audio: Option<bool>,
    pub include_voice: Option<bool>,
    pub thumbnail_from_screenshot: Option<bool>,
    pub include_embertide_link: Option<bool>,
    pub keep_screenshot: Option<bool>,
    pub fallback_to_screenshot: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteConfig {
    pub id: String,
    /// Lowercase 64-char hex SHA-256 of the raw route token placed in `/v1/dink/<token>`.
    pub token_sha256: String,
    /// Allowlisted upstream Discord webhook URL.
    pub discord_webhook_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render: Option<RouteRenderOverrides>,
}

/// Optional per-request overrides parsed from URL query params or `"e4d_render"` in `payload_json`.
/// All values are strictly clamped so untrusted callers cannot exceed server resource budgets.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RequestRenderOverrides {
    #[serde(alias = "res")]
    pub resolution: Option<String>,
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub fps: Option<u32>,
    #[serde(alias = "duration")]
    pub max_duration_s: Option<f64>,
    pub trim_mode: Option<TrimMode>,
    pub camera: Option<String>,
    #[serde(alias = "yaw")]
    pub yaw_deg: Option<f32>,
    #[serde(alias = "pitch")]
    pub pitch_deg: Option<f32>,
    #[serde(alias = "distance")]
    pub distance_tiles: Option<f32>,
    #[serde(alias = "orbit_speed")]
    pub orbit_deg_per_sec: Option<f32>,
    #[serde(alias = "hud")]
    pub show_hud: Option<bool>,
    #[serde(alias = "audio")]
    pub enable_audio: Option<bool>,
    #[serde(alias = "voice", alias = "mic")]
    pub include_voice: Option<bool>,
    #[serde(alias = "thumbnail")]
    pub thumbnail_from_screenshot: Option<bool>,
    #[serde(alias = "embertide_link")]
    pub include_embertide_link: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct EffectiveJobSettings {
    pub render: RenderOptions,
    pub thumbnail_from_screenshot: bool,
    pub include_embertide_link: bool,
    pub keep_screenshot: bool,
    pub fallback_to_screenshot: bool,
}

pub fn parse_camera_mode(s: &str) -> Result<CameraMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "recorded" | "auto" => Ok(CameraMode::Recorded),
        "follow" => Ok(CameraMode::Follow),
        "orbit" => Ok(CameraMode::Orbit),
        "isometric" | "iso" => Ok(CameraMode::Isometric),
        other => bail!(
            "unsupported camera mode '{}' (expected recorded, follow, orbit, isometric)",
            other
        ),
    }
}

pub fn parse_x264_preset(s: &str) -> Result<&'static str> {
    match s.trim().to_ascii_lowercase().as_str() {
        "ultrafast" => Ok("ultrafast"),
        "superfast" => Ok("superfast"),
        "veryfast" => Ok("veryfast"),
        "faster" => Ok("faster"),
        "fast" => Ok("fast"),
        "medium" => Ok("medium"),
        other => bail!("unsupported x264 preset '{}'", other),
    }
}

pub fn generate_route_token() -> String {
    let mut bytes = [0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut bytes);
    URL_SAFE_NO_PAD.encode(bytes)
}

pub fn hash_token_hex(raw_token: &str) -> String {
    let digest = Sha256::digest(raw_token.as_bytes());
    hex_encode(&digest)
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn hex_decode_32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = from_hex_digit(bytes[i * 2])?;
        let lo = from_hex_digit(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn from_hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Constant-time verification of a raw token against a 64-char hex SHA-256 digest.
pub fn verify_token_hash(raw_token: &str, expected_hex: &str) -> bool {
    let Some(expected) = hex_decode_32(expected_hex) else {
        return false;
    };
    let actual = Sha256::digest(raw_token.as_bytes());
    bool::from(actual.as_slice().ct_eq(&expected))
}

/// Strict allowlist check on upstream webhook URLs to prevent SSRF.
pub fn validate_discord_webhook_url(raw: &str, allow_insecure_upstream: bool) -> Result<()> {
    let parsed = Url::parse(raw).with_context(|| "invalid webhook URL syntax")?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        bail!("webhook URL must not contain userinfo credentials");
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| anyhow!("webhook URL missing host"))?
        .to_ascii_lowercase();

    if allow_insecure_upstream
        && matches!(parsed.scheme(), "http" | "https")
        && matches!(host.as_str(), "127.0.0.1" | "localhost" | "::1" | "[::1]")
    {
        return Ok(());
    }

    if parsed.scheme() != "https" {
        bail!("Discord webhook URL must use https://");
    }
    if parsed.port().is_some() {
        bail!("Discord webhook URL must not specify a non-default port");
    }
    if !ALLOWED_DISCORD_HOSTS.contains(&host.as_str()) {
        bail!(
            "upstream host '{}' is not an allowlisted Discord webhook domain",
            host
        );
    }

    let segs: Vec<&str> = parsed
        .path_segments()
        .map(|s| s.collect())
        .unwrap_or_default();
    let valid_path = match segs.as_slice() {
        ["api", "webhooks", id, token] => {
            !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()) && token.len() >= 16
        }
        ["api", ver, "webhooks", id, token]
            if ver.starts_with('v') && ver[1..].bytes().all(|b| b.is_ascii_digit()) =>
        {
            !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()) && token.len() >= 16
        }
        _ => false,
    };
    if !valid_path {
        bail!("Discord webhook URL must match /api/webhooks/<id>/<token>");
    }
    Ok(())
}

impl ServiceConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)
            .with_context(|| format!("reading service config {}", path.display()))?;
        let slice = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&bytes);
        let cfg: Self = serde_json::from_slice(slice)
            .with_context(|| format!("parsing JSON service config {}", path.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.version != CONFIG_VERSION {
            bail!(
                "unsupported config version {} (expected {})",
                self.version,
                CONFIG_VERSION
            );
        }
        if self.listen.trim().is_empty() {
            bail!("listen address must not be empty");
        }
        if self.cache_dir.trim().is_empty() {
            bail!("cache_dir must not be empty");
        }
        if self.worker.concurrency == 0 || self.worker.concurrency > 32 {
            bail!("worker.concurrency must be between 1 and 32");
        }
        if self.worker.max_queue == 0 || self.worker.max_queue > 1024 {
            bail!("worker.max_queue must be between 1 and 1024");
        }
        if self.worker.render_threads == 0 || self.worker.render_threads > 64 {
            bail!("worker.render_threads must be between 1 and 64");
        }
        if self.worker.render_timeout_secs < 5 || self.worker.render_timeout_secs > 600 {
            bail!("worker.render_timeout_secs must be between 5 and 600");
        }
        if self.worker.max_e4d_compressed_bytes == 0
            || self.worker.max_e4d_compressed_bytes > self.worker.max_upload_bytes
        {
            bail!("worker.max_e4d_compressed_bytes must be > 0 and <= max_upload_bytes");
        }
        if self.worker.max_e4d_decompressed_bytes < 64 * 1024 {
            bail!("worker.max_e4d_decompressed_bytes must be at least 64 KiB");
        }
        if self.worker.max_discord_bytes < 256 * 1024
            || self.worker.max_discord_bytes > 25 * 1024 * 1024
        {
            bail!("worker.max_discord_bytes must be between 256 KiB and 25 MiB");
        }
        if self.local_watch.wait_secs > 60 {
            bail!("local_watch.wait_secs must be <= 60");
        }
        if self.local_watch.lookback_secs > 120 {
            bail!("local_watch.lookback_secs must be <= 120");
        }

        validate_dims(self.defaults.width, self.defaults.height)?;
        if self.defaults.fps < 10 || self.defaults.fps > 60 {
            bail!("defaults.fps must be between 10 and 60");
        }
        if self.defaults.max_duration_s < 1.0 || self.defaults.max_duration_s > 60.0 {
            bail!("defaults.max_duration_s must be between 1.0 and 60.0 seconds");
        }
        if self.defaults.crf < 16 || self.defaults.crf > 35 {
            bail!("defaults.crf must be between 16 and 35");
        }
        parse_camera_mode(&self.defaults.camera)?;
        parse_x264_preset(&self.defaults.preset)?;

        if self.routes.is_empty() {
            bail!("at least one route must be configured");
        }
        let mut seen_ids = HashSet::new();
        let mut seen_hashes = HashSet::new();
        for route in &self.routes {
            if route.id.trim().is_empty()
                || !route
                    .id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
            {
                bail!("invalid route id '{}'", route.id);
            }
            if !seen_ids.insert(route.id.clone()) {
                bail!("duplicate route id '{}'", route.id);
            }
            if hex_decode_32(&route.token_sha256).is_none() {
                bail!("route '{}' has invalid token_sha256 (expected 64 hex chars)", route.id);
            }
            let norm_hash = route.token_sha256.to_ascii_lowercase();
            if !seen_hashes.insert(norm_hash) {
                bail!("duplicate token_sha256 detected on route '{}'", route.id);
            }
            validate_discord_webhook_url(&route.discord_webhook_url, self.allow_insecure_upstream)
                .with_context(|| format!("validating discord_webhook_url for route '{}'", route.id))?;
            if let Some(ref ov) = route.render {
                if let Some(ref r) = ov.resolution {
                    if resolve_resolution_preset(r).is_none() {
                        bail!("route '{}' has unknown resolution preset '{}'", route.id, r);
                    }
                }
                if let (Some(w), Some(h)) = (ov.width, ov.height) {
                    validate_dims(w, h)?;
                }
                if let Some(ref c) = ov.camera {
                    parse_camera_mode(c)?;
                }
                if let Some(ref p) = ov.preset {
                    parse_x264_preset(p)?;
                }
            }
        }
        Ok(())
    }

    /// Authenticate a raw route token from `/v1/dink/<token>` in constant time across all routes.
    pub fn authenticate_route(&self, raw_token: &str) -> Option<&RouteConfig> {
        if raw_token.len() < 16 || raw_token.len() > 256 {
            return None;
        }
        let mut matched: Option<&RouteConfig> = None;
        for route in &self.routes {
            if verify_token_hash(raw_token, &route.token_sha256) {
                matched = Some(route);
            }
        }
        matched
    }

    /// Resolve effective render options for a job by layering:
    /// service defaults -> route overrides -> clamped per-request overrides.
    pub fn resolve_job_settings(
        &self,
        route: &RouteConfig,
        req: &RequestRenderOverrides,
    ) -> EffectiveJobSettings {
        let d = &self.defaults;
        let mut width = d.width;
        let mut height = d.height;
        let mut fps = d.fps;
        let mut max_duration_s = d.max_duration_s;
        let mut trim_mode = d.trim_mode;
        let mut cam_mode = parse_camera_mode(&d.camera).unwrap_or(CameraMode::Recorded);
        let mut yaw_deg = d.yaw_deg;
        let mut pitch_deg = d.pitch_deg;
        let mut distance_tiles = d.distance_tiles;
        let mut orbit_deg_per_sec = d.orbit_deg_per_sec;
        let mut crf = d.crf;
        let mut preset = d.preset.clone();
        let mut show_hud = d.show_hud;
        let mut enable_audio = d.enable_audio;
        let mut include_voice = d.include_voice;
        let mut thumbnail_from_screenshot = d.thumbnail_from_screenshot;
        let mut include_embertide_link = d.include_embertide_link;
        let mut keep_screenshot = d.keep_screenshot;
        let mut fallback_to_screenshot = d.fallback_to_screenshot;

        if let Some(ref r) = route.render {
            if let Some(ref name) = r.resolution {
                if let Some((w, h)) = resolve_resolution_preset(name) {
                    width = w;
                    height = h;
                }
            }
            if let Some(w) = r.width {
                width = w;
            }
            if let Some(h) = r.height {
                height = h;
            }
            if let Some(v) = r.fps {
                fps = v;
            }
            if let Some(v) = r.max_duration_s {
                max_duration_s = v;
            }
            if let Some(v) = r.trim_mode {
                trim_mode = v;
            }
            if let Some(ref c) = r.camera {
                if let Ok(m) = parse_camera_mode(c) {
                    cam_mode = m;
                }
            }
            if let Some(v) = r.yaw_deg {
                yaw_deg = v;
            }
            if let Some(v) = r.pitch_deg {
                pitch_deg = v;
            }
            if let Some(v) = r.distance_tiles {
                distance_tiles = v;
            }
            if let Some(v) = r.orbit_deg_per_sec {
                orbit_deg_per_sec = v;
            }
            if let Some(v) = r.crf {
                crf = v;
            }
            if let Some(ref p) = r.preset {
                if let Ok(valid) = parse_x264_preset(p) {
                    preset = valid.to_string();
                }
            }
            if let Some(v) = r.show_hud {
                show_hud = v;
            }
            if let Some(v) = r.enable_audio {
                enable_audio = v;
            }
            if let Some(v) = r.include_voice {
                include_voice = v;
            }
            if let Some(v) = r.thumbnail_from_screenshot {
                thumbnail_from_screenshot = v;
            }
            if let Some(v) = r.include_embertide_link {
                include_embertide_link = v;
            }
            if let Some(v) = r.keep_screenshot {
                keep_screenshot = v;
            }
            if let Some(v) = r.fallback_to_screenshot {
                fallback_to_screenshot = v;
            }
        }

        // Per-request overrides are tightly clamped so a caller cannot exceed server/route ceilings.
        let max_allowed_dur = max_duration_s;
        let max_allowed_fps = fps.max(30);
        if let Some(ref name) = req.resolution {
            if let Some((w, h)) = resolve_resolution_preset(name) {
                width = w;
                height = h;
            }
        }
        if let Some(w) = req.width {
            width = w.clamp(320, 1280) & !1;
        }
        if let Some(h) = req.height {
            height = h.clamp(240, 720) & !1;
        }
        if let Some(v) = req.fps {
            fps = v.clamp(10, max_allowed_fps);
        }
        if let Some(v) = req.max_duration_s {
            if v.is_finite() {
                max_duration_s = v.clamp(1.0, max_allowed_dur);
            }
        }
        if let Some(v) = req.trim_mode {
            trim_mode = v;
        }
        if let Some(ref c) = req.camera {
            if let Ok(m) = parse_camera_mode(c) {
                cam_mode = m;
            }
        }
        if let Some(v) = req.yaw_deg {
            if v.is_finite() {
                yaw_deg = v.rem_euclid(360.0);
            }
        }
        if let Some(v) = req.pitch_deg {
            if v.is_finite() {
                pitch_deg = v.clamp(5.0, 82.0);
            }
        }
        if let Some(v) = req.distance_tiles {
            if v.is_finite() {
                distance_tiles = v.clamp(4.0, 30.0);
            }
        }
        if let Some(v) = req.orbit_deg_per_sec {
            if v.is_finite() {
                orbit_deg_per_sec = v.clamp(-60.0, 60.0);
            }
        }
        if let Some(v) = req.show_hud {
            show_hud = v;
        }
        if let Some(v) = req.enable_audio {
            enable_audio = v;
        }
        if let Some(v) = req.include_voice {
            include_voice = v;
        }
        if let Some(v) = req.thumbnail_from_screenshot {
            thumbnail_from_screenshot = v;
        }
        if let Some(v) = req.include_embertide_link {
            include_embertide_link = v;
        }

        width = width.clamp(320, 1280) & !1;
        height = height.clamp(240, 720) & !1;

        EffectiveJobSettings {
            render: RenderOptions {
                width,
                height,
                fps,
                start_s: 0.0,
                max_duration_s: Some(max_duration_s),
                trim_mode,
                camera: CameraConfig {
                    mode: cam_mode,
                    yaw_deg,
                    pitch_deg,
                    distance_tiles,
                    fov_deg: 50.0,
                    orbit_deg_per_sec,
                },
                crf,
                preset,
                threads: Some(self.worker.render_threads),
                ffmpeg_bin: self.ffmpeg_bin.clone(),
                show_hud,
                enable_audio,
                include_voice,
                voice_audio: None,
                thumbnail_image: None,
                cache_id_override: None,
                dump_frame_png: None,
                deadline: None,
                render_timeout: None,
                low_priority: self.worker.low_priority,
                graphics: self.graphics.clone(),
            },
            thumbnail_from_screenshot,
            include_embertide_link,
            keep_screenshot,
            fallback_to_screenshot,
        }
    }
}

fn validate_dims(width: usize, height: usize) -> Result<()> {
    if !(320..=1920).contains(&width) || !(240..=1080).contains(&height) {
        bail!(
            "resolution {}x{} out of supported bounds (320x240..=1920x1080)",
            width,
            height
        );
    }
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        bail!("resolution {}x{} must have even width and height", width, height);
    }
    Ok(())
}

/// Write a private service configuration file without overwriting existing files unless `overwrite` is true.
pub fn write_private_config(path: &Path, cfg: &ServiceConfig, overwrite: bool) -> Result<()> {
    cfg.validate()?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("creating directory {}", parent.display()))?;
        }
    }
    let json = serde_json::to_vec_pretty(cfg)?;
    let mut opts = OpenOptions::new();
    opts.write(true);
    if overwrite {
        opts.create(true).truncate(true);
    } else {
        opts.create_new(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(path)
        .with_context(|| format!("writing private config {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = file.set_permissions(fs::Permissions::from_mode(0o600));
    }
    file.write_all(&json)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    Ok(())
}
