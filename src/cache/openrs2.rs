use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::cache::js5::{decompress_js5_container, unpack_group_files, ReferenceTable};

const OPENRS2_BASE: &str = "https://archive.openrs2.org";
const MAX_OPENRS2_INDEX_BYTES: u64 = 32 * 1024 * 1024;
const MAX_OPENRS2_GROUP_BYTES: u64 = 64 * 1024 * 1024;

static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

type ArchiveGroupMap = HashMap<(u8, u32), Arc<HashMap<u32, Vec<u8>>>>;
type RawGroupMap = HashMap<(u8, u32), Arc<Vec<u8>>>;

fn read_bounded(reader: impl Read, max_bytes: u64, label: &str) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    reader
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("reading {}", label))?;
    if buf.len() as u64 > max_bytes {
        bail!("{} exceeded maximum allowed size of {} bytes", label, max_bytes);
    }
    Ok(buf)
}

fn write_atomic_temp(dest: &Path, bytes: &[u8]) {
    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let base_name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("cache");
    let tmp = dest.with_file_name(format!(".{}.{}.{}.tmp", base_name, pid, seq));
    if fs::write(&tmp, bytes).is_ok() {
        if fs::rename(&tmp, dest).is_err() {
            let _ = fs::remove_file(&tmp);
        }
    } else {
        let _ = fs::remove_file(&tmp);
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct OpenRs2CacheEntry {
    id: u32,
    scope: String,
    game: String,
    environment: String,
    #[serde(default)]
    builds: Vec<OpenRs2Build>,
    #[serde(default)]
    timestamp: Option<String>,
    #[serde(default)]
    valid_groups: Option<u64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct OpenRs2Build {
    major: Option<i32>,
}

/// On-demand OpenRS2 cache client with local disk caching and in-memory memoization.
pub struct OpenRs2Cache {
    cache_id: u32,
    revision: i32,
    disk_dir: PathBuf,
    agent: ureq::Agent,
    ref_tables: Mutex<HashMap<u8, Arc<ReferenceTable>>>,
    /// index -> group -> file_id -> decompressed bytes (Arc-shared to avoid cloning 55k-entry config tables)
    archive_files: Mutex<ArchiveGroupMap>,
    /// index -> group -> raw decompressed group payload (for single-file groups like Index 7 models)
    raw_groups: Mutex<RawGroupMap>,
    fetched_bytes: Mutex<u64>,
    fetched_count: Mutex<u64>,
}

impl OpenRs2Cache {
    pub fn open_for_revision(root_cache_dir: &Path, target_revision: i32, override_cache_id: Option<u32>) -> Result<Self> {
        fs::create_dir_all(root_cache_dir)
            .with_context(|| format!("creating cache dir {}", root_cache_dir.display()))?;

        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(10))
            .timeout_read(Duration::from_secs(30))
            .user_agent(concat!(
                "e4d-render/",
                env!("CARGO_PKG_VERSION"),
                " (OSRS 3D replay renderer)"
            ))
            .build();

        let (cache_id, resolved_rev) = if let Some(id) = override_cache_id {
            (id, target_revision)
        } else {
            Self::resolve_cache_id(&agent, root_cache_dir, target_revision)?
        };

        let disk_dir = root_cache_dir.join(format!("openrs2-{}", cache_id));
        fs::create_dir_all(&disk_dir)?;

        Ok(Self {
            cache_id,
            revision: resolved_rev,
            disk_dir,
            agent,
            ref_tables: Mutex::new(HashMap::new()),
            archive_files: Mutex::new(HashMap::new()),
            raw_groups: Mutex::new(HashMap::new()),
            fetched_bytes: Mutex::new(0),
            fetched_count: Mutex::new(0),
        })
    }

    pub fn cache_id(&self) -> u32 {
        self.cache_id
    }

    pub fn revision(&self) -> i32 {
        self.revision
    }

    pub fn network_stats(&self) -> (u64, u64) {
        (*self.fetched_count.lock().unwrap(), *self.fetched_bytes.lock().unwrap())
    }

    fn fetch_osrs_index(agent: &ureq::Agent, index_path: &Path) -> Result<Vec<OpenRs2CacheEntry>> {
        let url = format!("{}/caches.json", OPENRS2_BASE);
        let resp = agent
            .get(&url)
            .call()
            .with_context(|| format!("fetching {}", url))?;
        let body = read_bounded(resp.into_reader(), MAX_OPENRS2_INDEX_BYTES, "OpenRS2 caches.json")?;
        let parsed: Vec<OpenRs2CacheEntry> = serde_json::from_slice(&body)
            .context("parsing OpenRS2 caches.json")?;
        // Keep only OSRS live entries in our local cached index file so it's tiny & fast to reload.
        let osrs: Vec<OpenRs2CacheEntry> = parsed
            .into_iter()
            .filter(|e| e.scope == "runescape" && e.game == "oldschool" && e.environment == "live")
            .collect();
        if let Ok(encoded) = serde_json::to_vec(&osrs) {
            write_atomic_temp(index_path, &encoded);
        }
        Ok(osrs)
    }

    fn pick_best(entries: &[OpenRs2CacheEntry], target_revision: i32) -> (Option<u32>, Option<(u32, i32)>) {
        let mut best_exact: Option<&OpenRs2CacheEntry> = None;
        let mut best_nearest: Option<(&OpenRs2CacheEntry, i32)> = None;

        for e in entries {
            if e.scope != "runescape" || e.game != "oldschool" || e.environment != "live" {
                continue;
            }
            if e.valid_groups.unwrap_or(0) < 50_000 {
                continue;
            }
            for b in &e.builds {
                if let Some(major) = b.major {
                    if major == target_revision && best_exact.map(|cur| e.id > cur.id).unwrap_or(true) {
                        best_exact = Some(e);
                    }
                    let dist = (major - target_revision).abs();
                    let better = match best_nearest {
                        None => true,
                        Some((cur, cur_dist)) => dist < cur_dist || (dist == cur_dist && e.id > cur.id),
                    };
                    if better {
                        best_nearest = Some((e, dist));
                    }
                }
            }
        }
        let exact = best_exact.map(|e| e.id);
        let nearest = best_nearest.map(|(e, _)| {
            let rev = e.builds.iter().find_map(|b| b.major).unwrap_or(target_revision);
            (e.id, rev)
        });
        (exact, nearest)
    }

    fn resolve_cache_id(agent: &ureq::Agent, root_dir: &Path, target_revision: i32) -> Result<(u32, i32)> {
        let index_path = root_dir.join("openrs2-caches.json");
        let mut entries: Vec<OpenRs2CacheEntry> = if index_path.exists() {
            let bytes = fs::read(&index_path)?;
            serde_json::from_slice(&bytes).context("parsing cached openrs2-caches.json")?
        } else {
            Self::fetch_osrs_index(agent, &index_path)?
        };

        let (mut exact, mut nearest) = Self::pick_best(&entries, target_revision);
        // If we don't have an exact match for a newer OSRS revision (e.g. Wednesday update),
        // refresh openrs2-caches.json at most once every 10 minutes.
        if exact.is_none() {
            let stale = fs::metadata(&index_path)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|mt| mt.elapsed().ok())
                .map(|age| age > Duration::from_secs(600))
                .unwrap_or(true);
            if stale {
                if let Ok(fresh) = Self::fetch_osrs_index(agent, &index_path) {
                    entries = fresh;
                    let res = Self::pick_best(&entries, target_revision);
                    exact = res.0;
                    nearest = res.1;
                }
            }
        }

        if let Some(id) = exact {
            return Ok((id, target_revision));
        }
        if let Some((id, rev)) = nearest {
            return Ok((id, rev));
        }
        Err(anyhow!("no suitable OSRS live cache found in OpenRS2 index"))
    }

    /// Prune oldest cached `.dat` files under `root_cache_dir` if total disk size exceeds `max_bytes`.
    pub fn prune_disk_cache(root_cache_dir: &Path, max_bytes: u64) -> u64 {
        if max_bytes == 0 || !root_cache_dir.exists() {
            return 0;
        }
        let mut files: Vec<(PathBuf, u64, std::time::SystemTime)> = Vec::new();
        let mut stack = vec![root_cache_dir.to_path_buf()];
        let mut total = 0u64;
        while let Some(dir) = stack.pop() {
            let Ok(rd) = fs::read_dir(&dir) else { continue };
            for entry in rd.flatten() {
                let path = entry.path();
                let Ok(meta) = entry.metadata() else { continue };
                if meta.is_dir() {
                    stack.push(path);
                } else if path.extension().and_then(|e| e.to_str()) == Some("dat") {
                    let len = meta.len();
                    total += len;
                    let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
                    files.push((path, len, mtime));
                }
            }
        }
        if total <= max_bytes {
            return 0;
        }
        // Evict oldest files down to 85% of budget so we don't thrash on every job.
        let target = (max_bytes as f64 * 0.85) as u64;
        files.sort_by_key(|(_, _, mtime)| *mtime);
        let mut freed = 0u64;
        for (path, len, _) in files {
            if total.saturating_sub(freed) <= target {
                break;
            }
            if fs::remove_file(&path).is_ok() {
                freed += len;
            }
        }
        freed
    }

    fn fetch_raw_dat(&self, index: u8, group: u32) -> Result<Vec<u8>> {
        let local_path = self
            .disk_dir
            .join(format!("idx{}", index))
            .join(format!("{}.dat", group));
        if local_path.exists() {
            return fs::read(&local_path)
                .with_context(|| format!("reading cached {}", local_path.display()));
        }

        let url = format!(
            "{}/caches/runescape/{}/archives/{}/groups/{}.dat",
            OPENRS2_BASE, self.cache_id, index, group
        );
        let resp = self
            .agent
            .get(&url)
            .call()
            .with_context(|| format!("GET {}", url))?;
        let buf = read_bounded(resp.into_reader(), MAX_OPENRS2_GROUP_BYTES, &url)?;

        *self.fetched_bytes.lock().unwrap_or_else(|e| e.into_inner()) += buf.len() as u64;
        *self.fetched_count.lock().unwrap_or_else(|e| e.into_inner()) += 1;

        if let Some(parent) = local_path.parent() {
            fs::create_dir_all(parent)?;
        }
        write_atomic_temp(&local_path, &buf);
        Ok(buf)
    }

    /// Fetch and decompress a single JS5 group payload (Arc-shared zero-copy memoization).
    pub fn get_group_decompressed(&self, index: u8, group: u32) -> Result<Arc<Vec<u8>>> {
        if let Some(cached) = self.raw_groups.lock().unwrap().get(&(index, group)) {
            return Ok(Arc::clone(cached));
        }
        let raw = self.fetch_raw_dat(index, group)?;
        let dec = Arc::new(
            decompress_js5_container(&raw)
                .with_context(|| format!("decompressing index {} group {}", index, group))?,
        );
        self.raw_groups
            .lock()
            .unwrap()
            .insert((index, group), Arc::clone(&dec));
        Ok(dec)
    }

    /// Prefetch multiple groups concurrently using rayon so first-run cold cache fetches finish in ~1-2s.
    pub fn prefetch_groups(&self, items: &[(u8, u32)]) {
        use rayon::prelude::*;
        let missing: Vec<(u8, u32)> = items
            .iter()
            .copied()
            .filter(|&(idx, grp)| {
                let p = self
                    .disk_dir
                    .join(format!("idx{}", idx))
                    .join(format!("{}.dat", grp));
                !p.exists()
            })
            .collect();
        if missing.is_empty() {
            return;
        }
        // Cap network concurrency to 8 polite parallel fetches against OpenRS2.
        let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build();
        if let Ok(pool) = pool {
            pool.install(|| {
                missing.par_iter().for_each(|&(idx, grp)| {
                    let _ = self.fetch_raw_dat(idx, grp);
                });
            });
        }
    }

    /// Load Index 255 reference table for `index` (Arc-shared zero-copy memoization).
    pub fn get_reference_table(&self, index: u8) -> Result<Arc<ReferenceTable>> {
        if let Some(t) = self.ref_tables.lock().unwrap().get(&index) {
            return Ok(Arc::clone(t));
        }
        let raw = self.fetch_raw_dat(255, index as u32)?;
        let dec = decompress_js5_container(&raw)
            .with_context(|| format!("decompressing reference table for index {}", index))?;
        let table = Arc::new(
            ReferenceTable::parse(&dec)
                .with_context(|| format!("parsing reference table for index {}", index))?,
        );
        self.ref_tables
            .lock()
            .unwrap()
            .insert(index, Arc::clone(&table));
        Ok(table)
    }

    /// Unpack all files inside a multi-file group (e.g., Index 2 configs or Index 0 animation frame groups),
    /// returning an `Arc` handle so lookups never deep-clone 55,000-entry OSRS config tables.
    pub fn get_group_files(&self, index: u8, group: u32) -> Result<Arc<HashMap<u32, Vec<u8>>>> {
        if let Some(files) = self.archive_files.lock().unwrap().get(&(index, group)) {
            return Ok(Arc::clone(files));
        }
        let table = self.get_reference_table(index)?;
        let meta = table
            .groups
            .get(&group)
            .ok_or_else(|| anyhow!("group {} not found in index {} reference table", group, index))?;
        let dec = self.get_group_decompressed(index, group)?;
        let files = Arc::new(
            unpack_group_files(&dec, &meta.file_ids)
                .with_context(|| format!("unpacking files in index {} group {}", index, group))?,
        );
        self.archive_files
            .lock()
            .unwrap()
            .insert((index, group), Arc::clone(&files));
        Ok(files)
    }

    pub fn get_file(&self, index: u8, group: u32, file_id: u32) -> Result<Option<Vec<u8>>> {
        let files = self.get_group_files(index, group)?;
        Ok(files.get(&file_id).cloned())
    }

    /// Evict heavy per-scene decompressed buffers from RAM while keeping Index 2 (configs),
    /// Index 9 (textures), and reference tables warm. Evicted groups remain cached on disk in
    /// `disk_dir` so reloading them takes milliseconds without network traffic.
    pub fn trim_heavy_ram_caches(&self) -> usize {
        let mut evicted = 0usize;
        {
            let mut raw = self.raw_groups.lock().unwrap();
            evicted += raw.len();
            raw.clear();
            raw.shrink_to_fit();
        }
        {
            let mut arch = self.archive_files.lock().unwrap();
            let before = arch.len();
            arch.retain(|&(idx, _), _| idx == 2 || idx == 9);
            evicted += before.saturating_sub(arch.len());
            arch.shrink_to_fit();
        }
        evicted
    }
}
