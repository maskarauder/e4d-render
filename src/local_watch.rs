use flate2::read::GzDecoder;
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};
use tracing::debug;

use crate::config::LocalWatchConfig;

const MAX_CLAIMED_ENTRIES: usize = 4_096;
const MAX_CLIP_LINKS_BYTES: u64 = 8 * 1024 * 1024;
const DEFAULT_MAX_WATCH_DECOMPRESSED_BYTES: u64 = 128 * 1024 * 1024;

/// Matches incoming stock Dink webhooks (which only carry `payload_json` + screenshot PNG)
/// against newly written `.e4d` clips in RuneLite's local `3d-recorder` (Embertide) folder.
pub struct LocalClipMatcher {
    dir: PathBuf,
    wait_duration: Duration,
    lookback_duration: Duration,
    clips_only: bool,
    max_file_bytes: usize,
    max_decompressed_bytes: u64,
    claimed: Mutex<HashMap<PathBuf, SystemTime>>,
}

#[derive(Debug, Default)]
struct DinkHints {
    player_slugs: Vec<String>,
    event_tags: Vec<&'static str>,
}

impl LocalClipMatcher {
    pub fn from_config(
        cfg: &LocalWatchConfig,
        max_file_bytes: usize,
        max_decompressed_bytes: u64,
    ) -> Option<Self> {
        let dir = cfg
            .dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())?;
        Some(Self::new(
            PathBuf::from(dir),
            Duration::from_secs(cfg.wait_secs),
            Duration::from_secs(cfg.lookback_secs),
            cfg.clips_only,
            max_file_bytes,
            max_decompressed_bytes,
        ))
    }

    pub fn new(
        dir: PathBuf,
        wait_duration: Duration,
        lookback_duration: Duration,
        clips_only: bool,
        max_file_bytes: usize,
        max_decompressed_bytes: u64,
    ) -> Self {
        Self {
            dir,
            wait_duration,
            lookback_duration,
            clips_only,
            max_file_bytes,
            max_decompressed_bytes: max_decompressed_bytes.max(64 * 1024),
            claimed: Mutex::new(HashMap::new()),
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Wait up to `wait_duration` for a freshly flushed `.e4d` clip matching this Dink webhook.
    ///
    /// Why two phases? Embertide's `clipAfter` defaults to 5 seconds, so when Dink fires at `t=0`,
    /// the corresponding clip usually finishes writing around `t=+5s..+7s`.
    /// - Phase 1 polls every 200 ms for any unclaimed clip modified at or after `arrived_at - 2s`.
    /// - Phase 2 (only after `wait_duration` expires) falls back to unclaimed clips modified in
    ///   `[arrived_at - lookback_duration, arrived_at - 2s)` in case Dink retried or Embertide
    ///   flushed slightly earlier.
    pub async fn wait_for_matching_clip(
        &self,
        payload_json: Option<&str>,
    ) -> Option<(PathBuf, Vec<u8>)> {
        let arrived_at = SystemTime::now();
        let fresh_cutoff = arrived_at
            .checked_sub(Duration::from_secs(2))
            .unwrap_or(SystemTime::UNIX_EPOCH);
        let lookback_cutoff = arrived_at
            .checked_sub(self.lookback_duration)
            .unwrap_or(SystemTime::UNIX_EPOCH);
        let hints = extract_dink_hints(payload_json);

        let deadline = tokio::time::Instant::now() + self.wait_duration;
        loop {
            if let Some(found) = self.scan_and_claim(fresh_cutoff, arrived_at, &hints) {
                return Some(found);
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                break;
            }
            let sleep_for = (deadline - now).min(Duration::from_millis(200));
            tokio::time::sleep(sleep_for).await;
        }

        // Phase 2: fallback to slightly older unclaimed clips within lookback window.
        if self.lookback_duration > Duration::from_secs(2) {
            return self.scan_and_claim(lookback_cutoff, arrived_at, &hints);
        }
        None
    }

    fn scan_and_claim(
        &self,
        min_modified: SystemTime,
        arrived_at: SystemTime,
        hints: &DinkHints,
    ) -> Option<(PathBuf, Vec<u8>)> {
        if !self.dir.is_dir() {
            return None;
        }

        // Follow `3d-recorder` 0.10+'s optional `recording-folder.txt` relative subfolder
        // (checking it first, then falling back to the root `3d-recorder` folder).
        let mut scan_dirs = Vec::with_capacity(2);
        if let Some(sub) = resolve_recording_subfolder(&self.dir) {
            if sub.is_dir() {
                scan_dirs.push(sub);
            }
        }
        scan_dirs.push(self.dir.clone());

        let now = SystemTime::now();

        let claimed_snapshot: HashMap<PathBuf, SystemTime> = {
            let mut map = self.claimed.lock().unwrap_or_else(|e| e.into_inner());
            // Prune stale claim records older than 1 hour so memory stays bounded.
            map.retain(|_, ts| {
                now.duration_since(*ts)
                    .map(|d| d < Duration::from_secs(3600))
                    .unwrap_or(true)
            });
            map.clone()
        };

        let mut candidates: Vec<(i32, SystemTime, PathBuf)> = Vec::new();
        for dir in &scan_dirs {
            let Ok(entries) = fs::read_dir(dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if claimed_snapshot.contains_key(&path) {
                    continue;
                }
                let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                let lower = fname.to_ascii_lowercase();
                if !lower.ends_with(".e4d") || lower.starts_with('.') {
                    continue;
                }
                if self.clips_only && !lower.contains("-clip-") {
                    continue;
                }

                let Ok(meta) = entry.metadata() else {
                    continue;
                };
                if !meta.is_file() {
                    continue;
                }
                let len = meta.len();
                if len == 0 || len > self.max_file_bytes as u64 {
                    continue;
                }
                let Ok(modified) = meta.modified() else {
                    continue;
                };
                if modified < min_modified {
                    continue;
                }

                let mut score = 0i32;
                if !hints.player_slugs.is_empty()
                    && hints.player_slugs.iter().any(|slug| lower.contains(slug))
                {
                    score += 4;
                }
                if !hints.event_tags.is_empty()
                    && hints
                        .event_tags
                        .iter()
                        .any(|tag| lower.contains(&format!("-clip-{}", tag)))
                {
                    score += 2;
                }
                if modified >= arrived_at {
                    score += 1;
                }
                candidates.push((score, modified, path));
            }
        }

        // Prefer highest hint match score, then most recently modified.
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

        for (_score, _mtime, path) in candidates {
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            if bytes.is_empty() || bytes.len() > self.max_file_bytes {
                continue;
            }
            if !is_complete_e4d_payload_with_limit(&bytes, self.max_decompressed_bytes) {
                debug!(
                    clip = %path.display(),
                    "skipping incomplete .e4d file during local watch poll"
                );
                continue;
            }

            let mut map = self.claimed.lock().unwrap_or_else(|e| e.into_inner());
            if map.contains_key(&path) {
                continue;
            }
            if map.len() >= MAX_CLAIMED_ENTRIES {
                if let Some(oldest) = map
                    .iter()
                    .min_by_key(|(_, ts)| **ts)
                    .map(|(k, _)| k.clone())
                {
                    map.remove(&oldest);
                }
            }
            map.insert(path.clone(), SystemTime::now());
            return Some((path, bytes));
        }

        None
    }
}

/// Safely resolve `3d-recorder` 0.10+'s relative `recording-folder.txt` subfolder under `root`.
/// Matches `RecordingFolders.resolve`: rejects absolute paths, backslashes, colons, `.` / `..`
/// traversal segments, control characters, and files larger than 4 KiB.
pub fn resolve_recording_subfolder(root: &Path) -> Option<PathBuf> {
    let setting = root.join("recording-folder.txt");
    let meta = fs::metadata(&setting).ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > 4096 {
        return None;
    }
    let raw = fs::read_to_string(&setting).ok()?;
    let rel = raw.trim_end_matches(['\r', '\n']);
    if rel.is_empty()
        || rel.len() > 4096
        || rel.contains('\\')
        || rel.contains(':')
        || rel.chars().any(|c| c.is_control())
    {
        return None;
    }
    let mut out = root.to_path_buf();
    for part in rel.split('/') {
        if part.is_empty() || part == "." || part == ".." {
            return None;
        }
        out.push(part);
    }
    Some(out)
}

/// Extract optional player-name slug and event-type tags from a Dink `payload_json` body.
/// Used only as tie-breaking preferences when multiple clips exist in the same window.
fn extract_dink_hints(payload_json: Option<&str>) -> DinkHints {
    let mut hints = DinkHints::default();
    let Some(raw) = payload_json else {
        return hints;
    };
    let Ok(val) = serde_json::from_str::<Value>(raw) else {
        return hints;
    };

    if let Some(player) = val.get("playerName").and_then(|v| v.as_str()) {
        let trimmed = player.trim().to_ascii_lowercase();
        if !trimmed.is_empty() {
            let dashed = trimmed
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
                .collect::<String>();
            let squashed = trimmed
                .chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .collect::<String>();
            if !dashed.is_empty() {
                hints.player_slugs.push(dashed);
            }
            if !squashed.is_empty() && !hints.player_slugs.contains(&squashed) {
                hints.player_slugs.push(squashed);
            }
        }
    }

    if let Some(ev_type) = val.get("type").and_then(|v| v.as_str()) {
        let upper = ev_type.trim().to_ascii_uppercase();
        match upper.as_str() {
            "DEATH" => hints.event_tags.push("death"),
            "LOOT" | "CLUE" => {
                hints.event_tags.push("drop");
                hints.event_tags.push("loot");
            }
            "COLLECTION" => {
                hints.event_tags.push("collection_log");
                hints.event_tags.push("drop");
            }
            "PET" => hints.event_tags.push("pet"),
            "LEVEL" | "XP_MILESTONE" => hints.event_tags.push("level"),
            "KILL_COUNT" | "SPEEDRUN" => hints.event_tags.push("kill"),
            "PLAYER_KILL" | "PK" | "PVP" => {
                hints.event_tags.push("pvp_kill");
                hints.event_tags.push("kill");
            }
            "CHAT" => hints.event_tags.push("chat"),
            _ => {}
        }
        // `3d-recorder` 0.10+ "Clip Dink notifications" saves gameplay triggers as `*-clip-dink-*.e4d`.
        if !matches!(
            upper.as_str(),
            "" | "LOGIN" | "LOGOUT" | "BANK" | "TRADE" | "CHAT"
        ) {
            hints.event_tags.push("dink");
        }
    }

    hints
}

/// Fast completeness check ensuring a candidate `.e4d` file isn't mid-write or truncated.
/// - Gzipped `.e4d` files (standard `3d-recorder` output) are decompressed in bounded chunks to confirm
///   a valid gzip stream & CRC trailer, accepting both UTF-8 JSON Lines (`{`) and binary `E4D\x01`
///   (`45 34 44 01`) containers.
/// - Plain uncompressed `.e4d` files (JSON Lines or raw `E4D\x01`) are also accepted.
pub fn is_complete_e4d_payload(bytes: &[u8]) -> bool {
    is_complete_e4d_payload_with_limit(bytes, DEFAULT_MAX_WATCH_DECOMPRESSED_BYTES)
}

pub fn is_complete_e4d_payload_with_limit(bytes: &[u8], max_decompressed_bytes: u64) -> bool {
    if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        let mut dec = GzDecoder::new(bytes);
        let mut buf = [0u8; 8192];
        let mut head = Vec::with_capacity(16);
        let mut total = 0u64;
        let mut valid_magic = false;
        loop {
            match dec.read(&mut buf) {
                Ok(0) => return valid_magic && total > 16,
                Ok(n) => {
                    if head.len() < 16 {
                        let take = (16 - head.len()).min(n);
                        head.extend_from_slice(&buf[..take]);
                        if !valid_magic {
                            if head.len() >= 4 && &head[..4] == b"E4D\x01" {
                                valid_magic = true;
                            } else if let Some(first) =
                                head.iter().copied().find(|b| !b.is_ascii_whitespace())
                            {
                                if first == b'{' {
                                    valid_magic = true;
                                } else if head.len() >= 4 {
                                    return false;
                                }
                            }
                        }
                    }
                    total = total.saturating_add(n as u64);
                    if total > max_decompressed_bytes {
                        return false;
                    }
                }
                Err(_) => return false,
            }
        }
    }
    if bytes.len() as u64 > max_decompressed_bytes {
        return false;
    }
    if bytes.len() >= 16 && &bytes[..4] == b"E4D\x01" {
        return true;
    }
    let trimmed = bytes.iter().copied().find(|b| !b.is_ascii_whitespace());
    trimmed == Some(b'{') && bytes.iter().rev().find(|b| !b.is_ascii_whitespace()) == Some(&b'}')
}

/// Look up an active, public Embertide 3D web viewer URL (`https://embertide.gg/watch/?share=...`)
/// for `clip_filename` from RuneLite `3d-recorder`'s `clip-links.json`.
///
/// Strictly returns only the public `url` field (never exposes `owner_key`), validates the host is
/// `embertide.gg` over HTTPS, and skips expired links.
pub fn lookup_embertide_share_url(watch_dir: &Path, clip_filename: &str) -> Option<String> {
    let target = clip_filename.trim();
    if target.is_empty() {
        return None;
    }
    let links_path = watch_dir.join("clip-links.json");
    let meta = fs::metadata(&links_path).ok()?;
    if !meta.is_file() || meta.len() > MAX_CLIP_LINKS_BYTES {
        return None;
    }
    let raw = fs::read_to_string(&links_path).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let links = val.get("links")?.as_array()?;

    let now_ms = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);

    // Prefer exact filename match, falling back to case-insensitive match (Windows paths).
    let matched = links
        .iter()
        .find(|entry| entry.get("name").and_then(|v| v.as_str()) == Some(target))
        .or_else(|| {
            links.iter().find(|entry| {
                entry
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(|n| n.eq_ignore_ascii_case(target))
                    .unwrap_or(false)
            })
        })?;

    if let Some(exp) = matched.get("expires_at").and_then(|v| v.as_u64()) {
        if exp > 0 && now_ms > 0 && exp <= now_ms {
            return None;
        }
    }

    let raw_url = matched.get("url").and_then(|v| v.as_str())?.trim();
    sanitize_public_embertide_url(raw_url)
}

/// Wait briefly for `3d-recorder` to finish writing `clip-links.json` for `clip_filename`.
/// Returns immediately (0 ms) if a link is already present or if `clip-links.json` does not exist
/// (i.e. the user does not have Embertide clip sharing enabled).
pub async fn wait_for_embertide_share_url(
    watch_dir: &Path,
    clip_filename: &str,
    max_wait: Duration,
) -> Option<String> {
    if let Some(url) = lookup_embertide_share_url(watch_dir, clip_filename) {
        return Some(url);
    }
    if !watch_dir.join("clip-links.json").is_file() || max_wait.is_zero() {
        return None;
    }
    let deadline = tokio::time::Instant::now() + max_wait;
    loop {
        let now = tokio::time::Instant::now();
        if now >= deadline {
            return lookup_embertide_share_url(watch_dir, clip_filename);
        }
        tokio::time::sleep((deadline - now).min(Duration::from_millis(250))).await;
        if let Some(url) = lookup_embertide_share_url(watch_dir, clip_filename) {
            return Some(url);
        }
    }
}

/// Validate that a URL is a clean public HTTPS `embertide.gg` viewer URL and strip any accidental
/// private `key` query parameter (owner delete/edit secret).
pub fn sanitize_public_embertide_url(raw: &str) -> Option<String> {
    let mut parsed = url::Url::parse(raw).ok()?;
    if parsed.scheme() != "https" {
        return None;
    }
    if !parsed.username().is_empty() || parsed.password().is_some() || parsed.port().is_some() {
        return None;
    }
    let host = parsed.host_str()?.to_ascii_lowercase();
    if host != "embertide.gg" && host != "www.embertide.gg" {
        return None;
    }
    // Strip any accidental `key` query parameter or `#claim=` fragment so owner secrets never leak.
    let kept_pairs: Vec<(String, String)> = parsed
        .query_pairs()
        .filter(|(k, _)| !k.eq_ignore_ascii_case("key"))
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    if kept_pairs.is_empty() {
        parsed.set_query(None);
    } else {
        let mut qp = parsed.query_pairs_mut();
        qp.clear();
        for (k, v) in kept_pairs {
            qp.append_pair(&k, &v);
        }
    }
    if parsed
        .fragment()
        .map(|f| f.to_ascii_lowercase().contains("claim="))
        .unwrap_or(false)
    {
        parsed.set_fragment(None);
    }
    Some(parsed.to_string())
}
