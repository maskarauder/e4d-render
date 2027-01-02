pub mod audio;
pub mod autostart;
pub mod cache;
pub mod config;
pub mod discord;
pub mod e4d;
pub mod graphics;
pub mod hud;
pub mod local_watch;
pub mod platform;
pub mod queue;
pub mod raster;
pub mod scene;
pub mod server;
pub mod updater;
pub mod video;
pub mod worker;

use anyhow::{bail, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::{Duration, Instant};

use crate::cache::openrs2::OpenRs2Cache;
use crate::cache::AssetStore;
use crate::e4d::Recording;
use crate::graphics::{GraphicsConfig, ResolvedGraphicsProfile};
use crate::scene::{CameraConfig, SceneRenderer};
use crate::video::{decode_thumbnail_rgb24, save_png, VideoEncoder};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrimMode {
    /// Keep from `start_s` up to `start_s + max_duration_s`.
    #[default]
    Start,
    /// When the clip is longer than `max_duration_s`, keep the final `max_duration_s` seconds
    /// so deaths, loot drops, and level-ups at the end of a clip are always preserved.
    Tail,
    /// Center around the recording's `clip_at_s` trigger timestamp (with 3.5s post-trigger tail),
    /// falling back to `Tail` when `clip_at_s` is absent.
    AroundTrigger,
}

/// Named resolution presets (all even dimensions for H.264 `yuv420p`).
pub fn resolve_resolution_preset(name: &str) -> Option<(usize, usize)> {
    match name.trim().to_ascii_lowercase().as_str() {
        "fixed-raw" | "fixed_raw" | "334p" => Some((512, 334)),
        "fixed" | "classic" | "504p" => Some((768, 504)),
        "540p" | "qhd" => Some((960, 540)),
        "720p" | "hd" => Some((1280, 720)),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub width: usize,
    pub height: usize,
    pub fps: u32,
    pub start_s: f64,
    pub max_duration_s: Option<f64>,
    pub trim_mode: TrimMode,
    pub camera: CameraConfig,
    pub crf: u8,
    pub preset: String,
    pub threads: Option<usize>,
    pub ffmpeg_bin: String,
    pub show_hud: bool,
    pub enable_audio: bool,
    /// Mix embedded `osrs.microphone` PCM chunks from the `.e4d` recording into the rendered audio.
    pub include_voice: bool,
    pub voice_audio: Option<std::path::PathBuf>,
    /// Optional image (e.g., Dink's RuneLite screenshot) prepended as Frame 0 so Discord
    /// displays it as the inline video player's poster thumbnail.
    pub thumbnail_image: Option<std::path::PathBuf>,
    pub cache_id_override: Option<u32>,
    pub dump_frame_png: Option<(f64, std::path::PathBuf)>,
    /// Optional overall hard deadline covering both prefetch and rendering.
    pub deadline: Option<Instant>,
    /// Optional frame-rendering budget started AFTER OpenRS2 asset prefetch completes,
    /// so cold cache downloads never steal time from dense-scene rendering.
    pub render_timeout: Option<Duration>,
    /// Spawn child `ffmpeg` processes at lowered CPU priority (and hidden window on Windows).
    pub low_priority: bool,
    /// Optional RuneLite GPU / 117 HD graphics settings (defaults to classic OSRS software rendering).
    pub graphics: GraphicsConfig,
}

#[derive(Debug, Clone)]
pub struct RenderReport {
    pub cache_id: u32,
    pub cache_revision: i32,
    pub net_requests: u64,
    pub net_bytes: u64,
    pub frames_rendered: usize,
    pub clip_duration_s: f64,
    pub parse_time: Duration,
    pub cache_time: Duration,
    pub build_time: Duration,
    pub render_encode_time: Duration,
    pub total_time: Duration,
    pub output_bytes: u64,
}

/// Compute `(start_s, end_s)` for a recording according to `opts.trim_mode` and `opts.max_duration_s`.
pub fn compute_time_window(rec: &Recording, opts: &RenderOptions) -> (f64, f64) {
    let dur = rec.duration.max(0.1);
    match opts.max_duration_s {
        None => (opts.start_s.clamp(0.0, dur), dur),
        Some(max_d) if max_d <= 0.0 => (0.0, dur),
        Some(max_d) => match opts.trim_mode {
            TrimMode::Start => {
                let s = opts.start_s.clamp(0.0, dur);
                (s, (s + max_d).min(dur))
            }
            TrimMode::Tail => {
                if dur <= max_d {
                    (0.0, dur)
                } else {
                    ((dur - max_d).max(0.0), dur)
                }
            }
            TrimMode::AroundTrigger => {
                if dur <= max_d {
                    (0.0, dur)
                } else if let Some(trigger) = rec.clip_at_s {
                    let post = 3.5_f64.min(max_d * 0.25);
                    let end = (trigger + post).clamp(max_d, dur);
                    let start = (end - max_d).max(0.0);
                    (start, end)
                } else {
                    ((dur - max_d).max(0.0), dur)
                }
            }
        },
    }
}

pub fn render_e4d_to_mp4(
    input: &Path,
    output: &Path,
    cache_dir: &Path,
    opts: &RenderOptions,
) -> Result<RenderReport> {
    let t_total = Instant::now();

    let t0 = Instant::now();
    let rec = Recording::load(input)?;
    let parse_time = t0.elapsed();

    let t1 = Instant::now();
    let raw_cache = OpenRs2Cache::open_for_revision(cache_dir, rec.revision, opts.cache_id_override)?;
    let assets = AssetStore::new(raw_cache);
    let mut report = render_recording_with_assets(&rec, &assets, output, opts)?;
    report.parse_time = parse_time;
    report.cache_time += t1.elapsed().saturating_sub(report.total_time);
    report.total_time = t_total.elapsed();
    Ok(report)
}

/// Render an already-parsed `Recording` using an existing (optionally warm) `AssetStore`.
/// Used by long-running workers so OpenRS2 config archives remain decoded in RAM across clips.
pub fn render_recording_with_assets(
    rec: &Recording,
    assets: &AssetStore,
    output: &Path,
    opts: &RenderOptions,
) -> Result<RenderReport> {
    let t_total = Instant::now();
    if !(16..=4096).contains(&opts.width)
        || !(16..=4096).contains(&opts.height)
        || !opts.width.is_multiple_of(2)
        || !opts.height.is_multiple_of(2)
    {
        bail!(
            "invalid render resolution {}x{} (must be even and within 16..=4096)",
            opts.width,
            opts.height
        );
    }
    if !(1..=120).contains(&opts.fps) {
        bail!("invalid render fps {} (must be within 1..=120)", opts.fps);
    }
    let (net_req_before, net_bytes_before) = assets.raw.network_stats();

    let pool = if let Some(n) = opts.threads {
        Some(rayon::ThreadPoolBuilder::new().num_threads(n.max(1)).build()?)
    } else {
        None
    };

    let t1 = Instant::now();
    if let Some(ref p) = pool {
        p.install(|| SceneRenderer::prefetch_all_assets(rec, assets));
    } else {
        SceneRenderer::prefetch_all_assets(rec, assets);
    }
    let cache_time = t1.elapsed();

    if let Some(dl) = opts.deadline {
        if Instant::now() >= dl {
            bail!("render timed out during asset prefetch");
        }
    }

    // Start the dedicated render budget after asset prefetch completes so cold OpenRS2
    // downloads never eat into frame rendering time.
    let frame_deadline = match (
        opts.render_timeout.map(|d| Instant::now() + d),
        opts.deadline,
    ) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    let t2 = Instant::now();
    let resolved_gfx = ResolvedGraphicsProfile::resolve(&opts.graphics, rec.started_at_utc_ms);
    let renderer = if let Some(ref p) = pool {
        p.install(|| SceneRenderer::build_with_graphics(rec, assets, opts.show_hud, resolved_gfx))
    } else {
        SceneRenderer::build_with_graphics(rec, assets, opts.show_hud, resolved_gfx)
    };
    let build_time = t2.elapsed();

    if let Some((dump_t, ref png_path)) = opts.dump_frame_png {
        let clamped = dump_t.clamp(0.0, rec.duration);
        let rgb = renderer.render_frame(clamped, opts.width, opts.height, &opts.camera);
        save_png(png_path, opts.width, opts.height, &rgb)?;
    }

    let (start_s, end_s) = compute_time_window(rec, opts);
    let span = (end_s - start_s).max(0.1);
    let frame_count = ((span * opts.fps as f64).ceil() as usize).max(1);
    if frame_count > 36_000 {
        bail!(
            "render frame count {} exceeds maximum safety limit of 36000 frames",
            frame_count
        );
    }

    // Optional Frame-0 poster thumbnail (e.g. Dink's original RuneLite screenshot).
    // Discord strictly uses Frame 0 of the H.264 stream as the video thumbnail before Play is clicked.
    let thumb_rgb = opts.thumbnail_image.as_deref().and_then(|img_path| {
        decode_thumbnail_rgb24(
            &opts.ffmpeg_bin,
            img_path,
            opts.width,
            opts.height,
            opts.low_priority,
        )
        .ok()
    });
    let lead_in_s = if thumb_rgb.is_some() {
        1.0 / opts.fps.max(1) as f64
    } else {
        0.0
    };

    // Synthesize OSRS Index 4 game audio + optional embedded `osrs.microphone` voice track.
    struct TempWavGuard(std::path::PathBuf);
    impl Drop for TempWavGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let mut game_wav_guard: Option<TempWavGuard> = None;
    let has_embedded_audio =
        !rec.sounds.is_empty() || (opts.include_voice && !rec.voice_chunks.is_empty());
    if opts.enable_audio && has_embedded_audio {
        let wav_path = output.with_extension("game-audio.tmp.wav");
        match crate::audio::render_game_audio_wav(
            rec,
            assets,
            start_s,
            end_s,
            lead_in_s,
            opts.include_voice,
            &wav_path,
        ) {
            Ok(true) => {
                game_wav_guard = Some(TempWavGuard(wav_path));
            }
            Ok(false) => {}
            Err(_) => {
                let _ = std::fs::remove_file(&wav_path);
            }
        }
    }

    let t3 = Instant::now();
    let mut encoder = VideoEncoder::spawn(
        &opts.ffmpeg_bin,
        output,
        opts.width,
        opts.height,
        opts.fps,
        opts.crf,
        &opts.preset,
        opts.threads,
        game_wav_guard.as_ref().map(|g| g.0.as_path()),
        opts.voice_audio.as_deref(),
        opts.low_priority,
    )?;

    if let Some(ref thumb) = thumb_rgb {
        encoder.write_frame(thumb)?;
    }

    // Render in bounded parallel batches so RAM stays small (~40 MB) even on constrained VPS instances.
    let batch_size = opts.threads.unwrap_or(8).clamp(2, 16);
    let dt = 1.0 / opts.fps as f64;
    let mut f = 0usize;
    while f < frame_count {
        if let Some(dl) = frame_deadline {
            if Instant::now() >= dl {
                encoder.abort();
                bail!(
                    "render timed out at frame {}/{}",
                    f,
                    frame_count
                );
            }
        }
        let end = (f + batch_size).min(frame_count);
        let render_batch = || {
            (f..end)
                .into_par_iter()
                .map(|idx| {
                    let ts = start_s + (idx as f64) * dt;
                    renderer.render_frame(ts, opts.width, opts.height, &opts.camera)
                })
                .collect::<Vec<Vec<u8>>>()
        };
        let frames = if let Some(ref p) = pool {
            p.install(render_batch)
        } else {
            render_batch()
        };
        for rgb in frames {
            encoder.write_frame(&rgb)?;
        }
        f = end;
    }

    encoder.finish()?;
    let render_encode_time = t3.elapsed();
    let total_time = t_total.elapsed();
    let output_bytes = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0);
    let (net_req_after, net_bytes_after) = assets.raw.network_stats();

    Ok(RenderReport {
        cache_id: assets.raw.cache_id(),
        cache_revision: assets.raw.revision(),
        net_requests: net_req_after.saturating_sub(net_req_before),
        net_bytes: net_bytes_after.saturating_sub(net_bytes_before),
        frames_rendered: frame_count,
        clip_duration_s: span,
        parse_time: Duration::ZERO,
        cache_time,
        build_time,
        render_encode_time,
        total_time,
        output_bytes,
    })
}
