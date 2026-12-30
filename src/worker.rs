use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::task::JoinHandle;
use tracing::{debug, error, info, warn};

use crate::cache::openrs2::OpenRs2Cache;
use crate::cache::AssetStore;
use crate::config::{EffectiveJobSettings, RouteConfig, ServiceConfig};
use crate::discord::{build_e4d_filename, build_mp4_filename, AttachmentFile, DiscordClient};
use crate::e4d::Recording;
use crate::local_watch::wait_for_embertide_share_url;
use crate::queue::{JobQueueReceiver, RenderJob};
use crate::render_recording_with_assets;

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Keeps a bounded number of OSRS revision `AssetStore` instances warm in RAM so
/// subsequent clips on the same revision skip the ~1.1s OpenRS2 config archive unpack.
pub struct RevisionCachePool {
    cache_dir: PathBuf,
    max_revisions: usize,
    entries: Mutex<HashMap<i32, (Arc<AssetStore>, u64)>>,
    access_seq: AtomicU64,
}

impl RevisionCachePool {
    pub fn new(cache_dir: PathBuf, max_revisions: usize) -> Self {
        Self {
            cache_dir,
            max_revisions: max_revisions.max(1),
            entries: Mutex::new(HashMap::new()),
            access_seq: AtomicU64::new(1),
        }
    }

    pub fn get_or_open(&self, revision: i32) -> Result<Arc<AssetStore>> {
        let seq = self.access_seq.fetch_add(1, Ordering::Relaxed);
        {
            let mut map = self.entries.lock().unwrap();
            if let Some((store, last_used)) = map.get_mut(&revision) {
                *last_used = seq;
                return Ok(Arc::clone(store));
            }
        }

        // Open outside lock so network/disk I/O doesn't stall other revisions.
        let raw = OpenRs2Cache::open_for_revision(&self.cache_dir, revision, None)?;
        let store = Arc::new(AssetStore::new(raw));
        let _ = store.warm_configs();

        let mut map = self.entries.lock().unwrap();
        if let Some((existing, last_used)) = map.get_mut(&revision) {
            *last_used = seq;
            return Ok(Arc::clone(existing));
        }
        while map.len() >= self.max_revisions {
            if let Some((&oldest_rev, _)) = map.iter().min_by_key(|(_, (_, ts))| *ts) {
                map.remove(&oldest_rev);
            } else {
                break;
            }
        }
        map.insert(revision, (Arc::clone(&store), seq));
        Ok(store)
    }
}

pub struct WorkerPool {
    handles: Vec<JoinHandle<()>>,
}

impl WorkerPool {
    pub fn spawn(
        cfg: Arc<ServiceConfig>,
        queue: JobQueueReceiver,
        discord: Arc<DiscordClient>,
    ) -> Self {
        let cache_pool = Arc::new(RevisionCachePool::new(
            PathBuf::from(&cfg.cache_dir),
            cfg.worker.max_in_memory_revisions,
        ));
        let jobs_processed = Arc::new(AtomicU64::new(0));
        let mut handles = Vec::with_capacity(cfg.worker.concurrency);

        for worker_idx in 0..cfg.worker.concurrency {
            let cfg = Arc::clone(&cfg);
            let queue = queue.clone();
            let discord = Arc::clone(&discord);
            let cache_pool = Arc::clone(&cache_pool);
            let jobs_processed = Arc::clone(&jobs_processed);

            let handle = tokio::spawn(async move {
                info!(worker_idx, "render worker started");
                while let Some(job) = queue.next_job().await {
                    let route = match cfg.routes.iter().find(|r| r.id == job.route_id) {
                        Some(r) => r.clone(),
                        None => {
                            error!(job_id = %job.job_id, route_id = %job.route_id, "route missing for queued job");
                            queue.metrics().on_failed(false);
                            continue;
                        }
                    };
                    let settings = cfg.resolve_job_settings(&route, &job.overrides);
                    let res = process_render_job(
                        &cfg,
                        &route,
                        &settings,
                        &job,
                        &cache_pool,
                        &discord,
                    )
                    .await;

                    match res {
                        Ok(()) => {
                            queue.metrics().on_completed();
                        }
                        Err(err) => {
                            warn!(
                                job_id = %job.job_id,
                                route_id = %job.route_id,
                                error = %err,
                                "render job failed"
                            );
                            let mut fallback_sent = false;
                            if settings.fallback_to_screenshot
                                && (job.screenshot.is_some() || job.payload_json.is_some())
                            {
                                match discord
                                    .post_passthrough(
                                        &job.discord_webhook_url,
                                        job.thread_id.as_deref(),
                                        job.payload_json.as_deref(),
                                        job.screenshot.clone(),
                                    )
                                    .await
                                {
                                    Ok(()) => {
                                        fallback_sent = true;
                                        info!(
                                            job_id = %job.job_id,
                                            route_id = %job.route_id,
                                            "fallback Dink payload delivered to Discord"
                                        );
                                    }
                                    Err(fb_err) => {
                                        error!(
                                            job_id = %job.job_id,
                                            route_id = %job.route_id,
                                            error = %fb_err,
                                            "fallback Discord delivery also failed"
                                        );
                                    }
                                }
                            }
                            queue.metrics().on_failed(fallback_sent);
                        }
                    }

                    // Periodically enforce the OpenRS2 disk cache budget.
                    let n = jobs_processed.fetch_add(1, Ordering::Relaxed) + 1;
                    if cfg.cache_max_bytes > 0 && n % 10 == 0 {
                        let cache_dir = PathBuf::from(&cfg.cache_dir);
                        let max_bytes = cfg.cache_max_bytes;
                        let _ = tokio::task::spawn_blocking(move || {
                            let freed = OpenRs2Cache::prune_disk_cache(&cache_dir, max_bytes);
                            if freed > 0 {
                                info!(freed_bytes = freed, "pruned OpenRS2 disk cache");
                            }
                        })
                        .await;
                    }
                }
                info!(worker_idx, "render worker stopped");
            });
            handles.push(handle);
        }

        Self { handles }
    }

    pub async fn shutdown(self, timeout: Duration) {
        let join_all = async move {
            for h in self.handles {
                let _ = h.await;
            }
        };
        let _ = tokio::time::timeout(timeout, join_all).await;
    }
}

struct RenderedVideo {
    mp4_bytes: Vec<u8>,
    filename: String,
    e4d_filename: String,
    frames: usize,
    clip_duration_s: f64,
    total_ms: u128,
    reencoded: bool,
}

async fn process_render_job(
    cfg: &Arc<ServiceConfig>,
    _route: &RouteConfig,
    settings: &EffectiveJobSettings,
    job: &RenderJob,
    cache_pool: &Arc<RevisionCachePool>,
    discord: &Arc<DiscordClient>,
) -> Result<()> {
    let e4d_bytes = job.e4d_bytes.clone();
    let job_e4d_filename = job.e4d_filename.clone();
    let voice_audio = job.voice_audio.clone();
    let screenshot_for_thumb = if settings.thumbnail_from_screenshot {
        job.screenshot.clone()
    } else {
        None
    };
    let max_decompressed = cfg.worker.max_e4d_decompressed_bytes;
    let max_discord_bytes = cfg.worker.max_discord_bytes;
    let timeout_secs = cfg.worker.render_timeout_secs;
    let trim_heavy_caches = cfg.worker.trim_heavy_caches_after_job;
    let job_id = job.job_id.clone();
    let mut render_opts = settings.render.clone();
    let pool = Arc::clone(cache_pool);

    let rendered = tokio::task::spawn_blocking(move || -> Result<RenderedVideo> {
        let t_start = Instant::now();
        let deadline = t_start + Duration::from_secs(timeout_secs);
        render_opts.deadline = Some(deadline);

        // Stage optional voice audio sidecar into a RAII-cleaned temp file for FFmpeg mixing.
        let mut _voice_guard: Option<TempFileGuard> = None;
        if let Some(ref voice) = voice_audio {
            let ext = voice
                .filename
                .rsplit('.')
                .next()
                .filter(|e| {
                    matches!(
                        e.to_ascii_lowercase().as_str(),
                        "ogg" | "opus" | "wav" | "mp3" | "m4a" | "aac" | "webm"
                    )
                })
                .unwrap_or("audio");
            let vpath = std::env::temp_dir().join(format!("e4d-voice-{}.{}", job_id, ext));
            std::fs::write(&vpath, &voice.bytes)
                .with_context(|| format!("staging voice attachment {}", vpath.display()))?;
            render_opts.voice_audio = Some(vpath.clone());
            _voice_guard = Some(TempFileGuard(vpath));
        }

        // Stage Dink's screenshot into a RAII-cleaned temp file for Frame-0 poster thumbnail injection.
        let mut _thumb_guard: Option<TempFileGuard> = None;
        if let Some(ref img) = screenshot_for_thumb {
            let ext = img
                .filename
                .rsplit('.')
                .next()
                .filter(|e| {
                    matches!(
                        e.to_ascii_lowercase().as_str(),
                        "png" | "jpg" | "jpeg" | "webp"
                    )
                })
                .unwrap_or("png");
            let tpath = std::env::temp_dir().join(format!("e4d-thumb-{}.{}", job_id, ext));
            if std::fs::write(&tpath, &img.bytes).is_ok() {
                render_opts.thumbnail_image = Some(tpath.clone());
                _thumb_guard = Some(TempFileGuard(tpath));
            }
        }

        let rec = Recording::load_from_bytes(&e4d_bytes, max_decompressed)
            .context("parsing uploaded .e4d recording")?;
        let assets = pool
            .get_or_open(rec.revision)
            .with_context(|| format!("opening OpenRS2 cache for revision {}", rec.revision))?;

        struct HeavyCacheTrimGuard {
            assets: Arc<AssetStore>,
            enabled: bool,
        }
        impl Drop for HeavyCacheTrimGuard {
            fn drop(&mut self) {
                if self.enabled {
                    let evicted = self.assets.trim_heavy_caches();
                    debug!(evicted, "trimmed heavy in-memory asset caches after render job");
                }
            }
        }
        let _trim_guard = HeavyCacheTrimGuard {
            assets: Arc::clone(&assets),
            enabled: trim_heavy_caches,
        };

        let tmp_path = make_temp_mp4_path(&job_id, "pass1");
        let _guard1 = TempFileGuard(tmp_path.clone());

        let report = render_recording_with_assets(&rec, &assets, &tmp_path, &render_opts)?;
        let mut final_path = tmp_path;
        let mut final_bytes = report.output_bytes;
        let mut final_frames = report.frames_rendered;
        let mut final_dur = report.clip_duration_s;
        let mut reencoded = false;
        let mut _guard2: Option<TempFileGuard> = None;

        // Adaptive size-cap retry: if the MP4 exceeds Discord's ~9.5 MiB soft ceiling,
        // retry once with higher CRF and 75% resolution (rounded to even).
        if final_bytes > max_discord_bytes {
            if Instant::now() >= deadline {
                bail!(
                    "rendered MP4 ({} bytes) exceeded Discord limit ({} bytes) with no time left to re-encode",
                    final_bytes,
                    max_discord_bytes
                );
            }
            let mut retry_opts = render_opts.clone();
            retry_opts.crf = (retry_opts.crf + 5).min(32);
            retry_opts.width = ((retry_opts.width * 3) / 4).max(480) & !1;
            retry_opts.height = ((retry_opts.height * 3) / 4).max(270) & !1;

            let tmp_path2 = make_temp_mp4_path(&job_id, "pass2");
            _guard2 = Some(TempFileGuard(tmp_path2.clone()));

            let report2 = render_recording_with_assets(&rec, &assets, &tmp_path2, &retry_opts)?;
            final_path = tmp_path2;
            final_bytes = report2.output_bytes;
            final_frames = report2.frames_rendered;
            final_dur = report2.clip_duration_s;
            reencoded = true;

            if final_bytes > max_discord_bytes {
                bail!(
                    "re-encoded MP4 ({} bytes) still exceeds Discord limit ({} bytes)",
                    final_bytes,
                    max_discord_bytes
                );
            }
        }

        let mp4_bytes = std::fs::read(&final_path)
            .with_context(|| format!("reading rendered MP4 {}", final_path.display()))?;
        let filename = build_mp4_filename(&rec.player_name, rec.clip_reason.as_deref());
        let e4d_filename = build_e4d_filename(
            job_e4d_filename.as_deref(),
            &rec.player_name,
            rec.clip_reason.as_deref(),
        );

        Ok(RenderedVideo {
            mp4_bytes,
            filename,
            e4d_filename,
            frames: final_frames,
            clip_duration_s: final_dur,
            total_ms: t_start.elapsed().as_millis(),
            reencoded,
        })
    })
    .await
    .context("render worker task panicked or cancelled")??;

    let mp4_size = rendered.mp4_bytes.len();
    let mp4_attachment = AttachmentFile {
        filename: rendered.filename,
        content_type: "video/mp4".to_string(),
        bytes: rendered.mp4_bytes,
    };

    // Look up Embertide's official 3D viewer share link from `3d-recorder`'s `clip-links.json`
    // (returns in 0ms if already present or if `clip-links.json` does not exist).
    let embertide_url = if settings.include_embertide_link {
        match (cfg.local_watch.dir.as_deref(), job.e4d_filename.as_deref()) {
            (Some(watch_dir), Some(orig_name)) => {
                wait_for_embertide_share_url(
                    Path::new(watch_dir),
                    orig_name,
                    Duration::from_millis(1500),
                )
                .await
            }
            _ => None,
        }
    } else {
        None
    };

    // Optionally attach the source `.e4d` alongside the MP4 ONLY when no Embertide 3D web link
    // is already present (keeps Discord messages clean when "Share every clip" is on, while still
    // providing a downloadable `.e4d` fallback otherwise). Guard against exceeding Discord's
    // total attachment size ceiling.
    let e4d_attachment = if settings.attach_e4d && embertide_url.is_none() {
        let combined = mp4_size.saturating_add(job.e4d_bytes.len());
        if combined as u64 <= cfg.worker.max_discord_bytes {
            Some(AttachmentFile {
                filename: rendered.e4d_filename,
                content_type: "application/octet-stream".to_string(),
                bytes: job.e4d_bytes.clone(),
            })
        } else {
            warn!(
                job_id = %job.job_id,
                mp4_bytes = mp4_size,
                e4d_bytes = job.e4d_bytes.len(),
                limit = cfg.worker.max_discord_bytes,
                "skipping .e4d attachment so combined upload stays within Discord size limit"
            );
            None
        }
    } else {
        None
    };

    let kept_img = if settings.keep_screenshot {
        job.screenshot.clone()
    } else {
        None
    };
    let attached_e4d = e4d_attachment.is_some();

    discord
        .post_video(
            &job.discord_webhook_url,
            job.thread_id.as_deref(),
            job.payload_json.as_deref(),
            mp4_attachment,
            e4d_attachment,
            kept_img,
            embertide_url.as_deref(),
        )
        .await
        .context("posting rendered MP4 to Discord webhook")?;

    info!(
        job_id = %job.job_id,
        route_id = %job.route_id,
        frames = rendered.frames,
        clip_duration_s = rendered.clip_duration_s,
        mp4_bytes = mp4_size,
        attached_e4d,
        embertide_link = embertide_url.is_some(),
        total_ms = rendered.total_ms,
        reencoded = rendered.reencoded,
        "delivered rendered MP4 to Discord"
    );
    Ok(())
}

fn make_temp_mp4_path(job_id: &str, suffix: &str) -> PathBuf {
    let dir: PathBuf = std::env::temp_dir();
    dir.join(format!("e4d-render-{}-{}.mp4", job_id, suffix))
}

pub fn check_ffmpeg_available(ffmpeg_bin: &str) -> Result<String> {
    let mut cmd = std::process::Command::new(ffmpeg_bin);
    crate::platform::configure_child_command(&mut cmd, false);
    let out = cmd
        .arg("-version")
        .output()
        .with_context(|| format!("executing '{} -version'", ffmpeg_bin))?;
    if !out.status.success() {
        bail!("'{} -version' exited with {}", ffmpeg_bin, out.status);
    }
    let first_line = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .unwrap_or("ffmpeg")
        .trim()
        .to_string();
    Ok(first_line)
}

pub fn check_cache_dir_writable(cache_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(cache_dir)
        .with_context(|| format!("creating cache_dir {}", cache_dir.display()))?;
    let probe = cache_dir.join(".write-probe");
    std::fs::write(&probe, b"ok")
        .with_context(|| format!("writing probe file in {}", cache_dir.display()))?;
    let _ = std::fs::remove_file(&probe);
    Ok(())
}
