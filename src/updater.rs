use anyhow::{anyhow, bail, Context, Result};
use flate2::read::{DeflateDecoder, GzDecoder};
use flate2::Crc;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;
use subtle::ConstantTimeEq;

pub const RELEASE_REPO: &str = "maskarauder/e4d-render";
pub const SKIP_UPDATE_ENV: &str = "E4D_RENDER_SKIP_UPDATE";

const GITHUB_LATEST_RELEASE_URL: &str =
    "https://api.github.com/repos/maskarauder/e4d-render/releases/latest";
const ALLOWED_DOWNLOAD_PREFIX: &str =
    "https://github.com/maskarauder/e4d-render/releases/download/";
const MAX_RELEASE_JSON_BYTES: u64 = 1024 * 1024;
const MAX_CHECKSUMS_BYTES: u64 = 64 * 1024;
const MAX_ARCHIVE_BYTES: u64 = 32 * 1024 * 1024;
const MAX_BINARY_BYTES: usize = 32 * 1024 * 1024;
const MAX_TAR_STREAM_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseUpdate {
    pub tag: String,
    pub version: (u64, u64, u64),
    pub asset_name: String,
    pub asset_url: String,
    pub checksums_url: String,
    pub html_url: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateOutcome {
    UpToDate { current: String },
    AvailableReadOnly { current: String, latest: String, url: String },
    Installed { from: String, to: String, exe_path: PathBuf },
}

#[derive(Debug, Deserialize)]
struct GithubRelease {
    tag_name: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    assets: Vec<GithubAsset>,
}

#[derive(Debug, Deserialize)]
struct GithubAsset {
    name: String,
    browser_download_url: String,
}

/// Parse a strict `v?MAJOR.MINOR.PATCH` release tag (rejects pre-release suffixes like `-rc1`).
pub fn parse_semver(tag: &str) -> Option<(u64, u64, u64)> {
    let trimmed = tag.trim().strip_prefix('v').unwrap_or(tag.trim());
    let mut parts = trimmed.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next()?.parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

/// Return the release asset suffix and executable filename for the current OS/architecture.
pub fn current_platform_asset_spec() -> Option<(&'static str, &'static str, &'static str)> {
    if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        Some(("windows-x86_64", "zip", "e4d-render.exe"))
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        Some(("macos-arm64", "tar.gz", "e4d-render"))
    } else if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        Some(("macos-x86_64", "tar.gz", "e4d-render"))
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        Some(("linux-x86_64", "tar.gz", "e4d-render"))
    } else {
        None
    }
}

/// Validate that a GitHub Release asset download URL belongs strictly to this repository.
pub fn validate_release_download_url(raw: &str) -> Result<()> {
    let parsed = url::Url::parse(raw).context("parsing release download URL")?;
    if parsed.scheme() != "https" {
        bail!("release asset URL must use HTTPS");
    }
    if !parsed.username().is_empty() || parsed.password().is_some() || parsed.port().is_some() {
        bail!("release asset URL must not specify credentials or custom port");
    }
    if !raw.starts_with(ALLOWED_DOWNLOAD_PREFIX) {
        bail!(
            "release asset URL '{}' is outside allowed prefix '{}'",
            raw,
            ALLOWED_DOWNLOAD_PREFIX
        );
    }
    Ok(())
}

/// Parse a `SHA256SUMS.txt` file and return the lowercase 64-hex SHA-256 for `asset_name`.
pub fn lookup_sha256_in_checksums(checksums_txt: &str, asset_name: &str) -> Option<String> {
    for line in checksums_txt.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let hash = parts.next()?;
        let name = parts.next()?.trim_start_matches('*');
        if name == asset_name
            && hash.len() == 64
            && hash.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

/// Constant-time SHA-256 digest check against an expected lowercase 64-char hex string.
pub fn verify_sha256_hex(bytes: &[u8], expected_hex: &str) -> bool {
    if expected_hex.len() != 64 {
        return false;
    }
    let digest = Sha256::digest(bytes);
    let mut actual = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut actual, "{:02x}", b);
    }
    let expected_lower = expected_hex.to_ascii_lowercase();
    actual
        .as_bytes()
        .ct_eq(expected_lower.as_bytes())
        .into()
}

/// Remove any leftover `<exe>.old` left behind by a previous Windows self-update.
pub fn cleanup_stale_old_binary() {
    if let Ok(exe) = std::env::current_exe() {
        let old = old_backup_path(&exe);
        if old.is_file() {
            let _ = fs::remove_file(&old);
        }
    }
}

fn old_backup_path(exe: &Path) -> PathBuf {
    let mut os = exe.as_os_str().to_os_string();
    os.push(".old");
    PathBuf::from(os)
}

fn staged_new_path(exe: &Path) -> PathBuf {
    let mut os = exe.as_os_str().to_os_string();
    os.push(format!(".new.{}", std::process::id()));
    PathBuf::from(os)
}

fn make_agent(connect_secs: u64, read_secs: u64) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(connect_secs))
        .timeout_read(Duration::from_secs(read_secs))
        .user_agent(concat!("e4d-render/", env!("CARGO_PKG_VERSION")))
        .build()
}

fn read_bounded(reader: impl Read, max_bytes: u64, label: &str) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    reader
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("reading {}", label))?;
    if buf.len() as u64 > max_bytes {
        bail!("{} exceeded maximum size of {} bytes", label, max_bytes);
    }
    Ok(buf)
}

/// Check GitHub Releases for a newer stable release matching the current platform.
pub fn check_latest_release(current_version: &str) -> Result<Option<ReleaseUpdate>> {
    let current = parse_semver(current_version)
        .ok_or_else(|| anyhow!("invalid current version '{}'", current_version))?;
    let Some((suffix, ext, _bin_name)) = current_platform_asset_spec() else {
        return Ok(None);
    };

    let agent = make_agent(3, 8);
    let resp = agent
        .get(GITHUB_LATEST_RELEASE_URL)
        .set("Accept", "application/vnd.github+json")
        .set("X-GitHub-Api-Version", "2022-11-28")
        .call()
        .context("checking GitHub Releases for updates")?;
    let body = read_bounded(resp.into_reader(), MAX_RELEASE_JSON_BYTES, "GitHub release JSON")?;
    let rel: GithubRelease =
        serde_json::from_slice(&body).context("parsing GitHub release JSON")?;

    if rel.draft || rel.prerelease {
        return Ok(None);
    }
    let Some(latest) = parse_semver(&rel.tag_name) else {
        return Ok(None);
    };
    if latest <= current {
        return Ok(None);
    }

    let expected_asset = format!("e4d-render-{}-{}.{}", rel.tag_name, suffix, ext);
    let Some(asset) = rel.assets.iter().find(|a| a.name == expected_asset) else {
        return Ok(None);
    };
    let Some(checksums) = rel.assets.iter().find(|a| a.name == "SHA256SUMS.txt") else {
        bail!(
            "release {} is missing SHA256SUMS.txt; refusing unverified update",
            rel.tag_name
        );
    };

    validate_release_download_url(&asset.browser_download_url)?;
    validate_release_download_url(&checksums.browser_download_url)?;

    let html_url = if rel.html_url.starts_with("https://github.com/") {
        rel.html_url
    } else {
        format!(
            "https://github.com/{}/releases/tag/{}",
            RELEASE_REPO, rel.tag_name
        )
    };

    Ok(Some(ReleaseUpdate {
        tag: rel.tag_name,
        version: latest,
        asset_name: asset.name.clone(),
        asset_url: asset.browser_download_url.clone(),
        checksums_url: checksums.browser_download_url.clone(),
        html_url,
    }))
}

/// Download, SHA-256 verify, extract, Authenticode-verify (Windows), and atomically swap
/// the running executable with the latest signed GitHub Release.
pub fn check_and_apply_update() -> Result<UpdateOutcome> {
    let current = env!("CARGO_PKG_VERSION").to_string();
    let Some(update) = check_latest_release(&current)? else {
        return Ok(UpdateOutcome::UpToDate { current });
    };

    let exe_path = std::env::current_exe().context("resolving current executable path")?;
    let exe_dir = exe_path
        .parent()
        .ok_or_else(|| anyhow!("executable path has no parent directory"))?;

    // Check write permission next to the executable before downloading megabytes.
    let probe = exe_dir.join(format!(".e4d-update-probe-{}", std::process::id()));
    if fs::write(&probe, b"").is_err() {
        return Ok(UpdateOutcome::AvailableReadOnly {
            current,
            latest: update.tag,
            url: update.html_url,
        });
    }
    let _ = fs::remove_file(&probe);

    let (_, ext, bin_name) = current_platform_asset_spec()
        .ok_or_else(|| anyhow!("unsupported platform for self-update"))?;

    let agent = make_agent(5, 30);

    // 1. Download SHA256SUMS.txt
    let sums_resp = agent
        .get(&update.checksums_url)
        .call()
        .context("downloading SHA256SUMS.txt")?;
    let sums_bytes = read_bounded(sums_resp.into_reader(), MAX_CHECKSUMS_BYTES, "SHA256SUMS.txt")?;
    let sums_str =
        std::str::from_utf8(&sums_bytes).context("SHA256SUMS.txt is not valid UTF-8")?;
    let expected_sha256 = lookup_sha256_in_checksums(sums_str, &update.asset_name).ok_or_else(
        || {
            anyhow!(
                "SHA256SUMS.txt does not contain checksum for {}",
                update.asset_name
            )
        },
    )?;

    // 2. Download release archive & verify SHA-256
    let arc_resp = agent
        .get(&update.asset_url)
        .call()
        .with_context(|| format!("downloading {}", update.asset_name))?;
    let archive_bytes =
        read_bounded(arc_resp.into_reader(), MAX_ARCHIVE_BYTES, &update.asset_name)?;
    if !verify_sha256_hex(&archive_bytes, &expected_sha256) {
        bail!(
            "SHA-256 mismatch for {}; aborting update",
            update.asset_name
        );
    }

    // 3. Extract the single binary from the verified archive
    let binary_bytes = if ext == "zip" {
        extract_file_from_zip(&archive_bytes, bin_name, MAX_BINARY_BYTES)?
    } else {
        extract_file_from_tar_gz(&archive_bytes, bin_name, MAX_BINARY_BYTES)?
    };

    // 4. Write candidate next to the running binary (same filesystem for atomic rename)
    let staged_path = staged_new_path(&exe_path);
    struct StagedGuard(PathBuf, bool);
    impl Drop for StagedGuard {
        fn drop(&mut self) {
            if self.1 {
                let _ = fs::remove_file(&self.0);
            }
        }
    }
    let mut staged_guard = StagedGuard(staged_path.clone(), true);
    fs::write(&staged_path, &binary_bytes)
        .with_context(|| format!("writing staged update {}", staged_path.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&staged_path, fs::Permissions::from_mode(0o755))
            .context("setting executable permissions on updated binary")?;
    }

    // 5. On Windows, strictly require a valid Windows Authenticode signature on the new binary
    //    (and pin the signer display name to the current binary if the current binary is signed).
    #[cfg(windows)]
    {
        verify_windows_authenticode(&staged_path, Some(&exe_path))
            .context("Authenticode signature verification failed on downloaded release")?;
    }

    // 6. Atomically replace current executable (with rollback on Windows)
    replace_executable(&exe_path, &staged_path)?;
    staged_guard.1 = false;

    Ok(UpdateOutcome::Installed {
        from: current,
        to: update.tag,
        exe_path,
    })
}

fn replace_executable(current_exe: &Path, staged_new: &Path) -> Result<()> {
    #[cfg(windows)]
    {
        let backup = old_backup_path(current_exe);
        if backup.exists() {
            let _ = fs::remove_file(&backup);
        }
        fs::rename(current_exe, &backup)
            .with_context(|| format!("renaming running executable to {}", backup.display()))?;
        if let Err(err) = fs::rename(staged_new, current_exe) {
            // Roll back so the user is never left without an executable.
            let _ = fs::rename(&backup, current_exe);
            return Err(err).context("moving staged update into place");
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        fs::rename(staged_new, current_exe)
            .with_context(|| format!("replacing executable {}", current_exe.display()))?;
        Ok(())
    }
}

/// Re-launch the newly installed executable with the exact original arguments and
/// `E4D_RENDER_SKIP_UPDATE=1` so the updated process starts cleanly without looping.
pub fn relaunch_updated_binary(exe_path: &Path, background: bool) -> Result<()> {
    let orig_args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let mut cmd = Command::new(exe_path);
    cmd.args(&orig_args).env(SKIP_UPDATE_ENV, "1");

    #[cfg(unix)]
    {
        let _ = background;
        use std::os::unix::process::CommandExt;
        let err = cmd.exec();
        Err(err).context("re-executing updated e4d-render binary")
    }
    #[cfg(windows)]
    {
        if background {
            use std::process::Stdio;
            crate::platform::configure_child_command(&mut cmd, false);
            cmd.stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .env(crate::platform::DETACHED_BG_ENV, "1");
            cmd.spawn().context("launching updated background e4d-render")?;
            std::process::exit(0);
        } else {
            let status = cmd
                .status()
                .context("launching updated e4d-render executable")?;
            std::process::exit(status.code().unwrap_or(0));
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = background;
        let status = cmd.status().context("launching updated executable")?;
        std::process::exit(status.code().unwrap_or(0));
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust bounded ZIP and TAR.GZ single-file extractors (no external tools)
// ---------------------------------------------------------------------------

/// Extract a single file matching basename `target_filename` from a ZIP archive, verifying CRC-32
/// and rejecting path-traversal segments or payloads exceeding `max_bytes`.
pub fn extract_file_from_zip(
    zip_bytes: &[u8],
    target_filename: &str,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    if zip_bytes.len() < 22 {
        bail!("ZIP archive too short");
    }
    // Locate End of Central Directory record (PK\x05\x06) scanning backwards from the end.
    let min_eocd = zip_bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_pos = None;
    let mut pos = zip_bytes.len() - 22;
    loop {
        if &zip_bytes[pos..pos + 4] == b"PK\x05\x06" {
            let comment_len =
                u16::from_le_bytes([zip_bytes[pos + 20], zip_bytes[pos + 21]]) as usize;
            if pos + 22 + comment_len == zip_bytes.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
        if pos == min_eocd {
            break;
        }
        pos -= 1;
    }
    let eocd = eocd_pos.ok_or_else(|| anyhow!("ZIP end-of-central-directory record not found"))?;
    let total_entries =
        u16::from_le_bytes([zip_bytes[eocd + 10], zip_bytes[eocd + 11]]) as usize;
    let cd_size = u32::from_le_bytes([
        zip_bytes[eocd + 12],
        zip_bytes[eocd + 13],
        zip_bytes[eocd + 14],
        zip_bytes[eocd + 15],
    ]) as usize;
    let cd_offset = u32::from_le_bytes([
        zip_bytes[eocd + 16],
        zip_bytes[eocd + 17],
        zip_bytes[eocd + 18],
        zip_bytes[eocd + 19],
    ]) as usize;

    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or_else(|| anyhow!("ZIP central directory offset overflow"))?;
    if cd_end > eocd {
        bail!("ZIP central directory out of bounds");
    }

    let mut cur = cd_offset;
    for _ in 0..total_entries {
        if cur + 46 > cd_end || &zip_bytes[cur..cur + 4] != b"PK\x01\x02" {
            bail!("malformed ZIP central directory header");
        }
        let method = u16::from_le_bytes([zip_bytes[cur + 10], zip_bytes[cur + 11]]);
        let expected_crc = u32::from_le_bytes([
            zip_bytes[cur + 16],
            zip_bytes[cur + 17],
            zip_bytes[cur + 18],
            zip_bytes[cur + 19],
        ]);
        let comp_size = u32::from_le_bytes([
            zip_bytes[cur + 20],
            zip_bytes[cur + 21],
            zip_bytes[cur + 22],
            zip_bytes[cur + 23],
        ]) as usize;
        let uncomp_size = u32::from_le_bytes([
            zip_bytes[cur + 24],
            zip_bytes[cur + 25],
            zip_bytes[cur + 26],
            zip_bytes[cur + 27],
        ]) as usize;
        let name_len = u16::from_le_bytes([zip_bytes[cur + 28], zip_bytes[cur + 29]]) as usize;
        let extra_len = u16::from_le_bytes([zip_bytes[cur + 30], zip_bytes[cur + 31]]) as usize;
        let comment_len = u16::from_le_bytes([zip_bytes[cur + 32], zip_bytes[cur + 33]]) as usize;
        let local_off = u32::from_le_bytes([
            zip_bytes[cur + 42],
            zip_bytes[cur + 43],
            zip_bytes[cur + 44],
            zip_bytes[cur + 45],
        ]) as usize;

        let name_start = cur + 46;
        let name_end = name_start
            .checked_add(name_len)
            .ok_or_else(|| anyhow!("ZIP filename length overflow"))?;
        let next_cur = name_end
            .checked_add(extra_len)
            .and_then(|v| v.checked_add(comment_len))
            .ok_or_else(|| anyhow!("ZIP header advance overflow"))?;
        if next_cur > cd_end {
            bail!("ZIP central directory entry truncated");
        }

        let entry_name = std::str::from_utf8(&zip_bytes[name_start..name_end]).unwrap_or("");
        let safe_path = !entry_name
            .split(['/', '\\'])
            .any(|seg| seg == ".." || seg.contains(':'));
        let basename = entry_name.rsplit(['/', '\\']).next().unwrap_or("");

        if safe_path && basename == target_filename {
            if uncomp_size > max_bytes {
                bail!(
                    "ZIP entry '{}' ({} bytes) exceeds safety limit ({} bytes)",
                    entry_name,
                    uncomp_size,
                    max_bytes
                );
            }
            if local_off + 30 > zip_bytes.len()
                || &zip_bytes[local_off..local_off + 4] != b"PK\x03\x04"
            {
                bail!("malformed ZIP local file header for '{}'", entry_name);
            }
            let l_name_len =
                u16::from_le_bytes([zip_bytes[local_off + 26], zip_bytes[local_off + 27]]) as usize;
            let l_extra_len =
                u16::from_le_bytes([zip_bytes[local_off + 28], zip_bytes[local_off + 29]]) as usize;
            let data_start = local_off
                .checked_add(30)
                .and_then(|v| v.checked_add(l_name_len))
                .and_then(|v| v.checked_add(l_extra_len))
                .ok_or_else(|| anyhow!("ZIP local data offset overflow"))?;
            let data_end = data_start
                .checked_add(comp_size)
                .ok_or_else(|| anyhow!("ZIP compressed data size overflow"))?;
            if data_end > zip_bytes.len() {
                bail!("ZIP entry '{}' compressed payload truncated", entry_name);
            }
            let comp_slice = &zip_bytes[data_start..data_end];

            let out = match method {
                0 => {
                    if comp_slice.len() > max_bytes {
                        bail!("stored ZIP entry exceeds safety limit");
                    }
                    comp_slice.to_vec()
                }
                8 => {
                    let mut dec = DeflateDecoder::new(comp_slice).take(max_bytes as u64 + 1);
                    let mut buf = Vec::with_capacity(uncomp_size.min(1024 * 1024));
                    dec.read_to_end(&mut buf)
                        .with_context(|| format!("inflating ZIP entry '{}'", entry_name))?;
                    if buf.len() > max_bytes {
                        bail!("inflated ZIP entry exceeds safety limit");
                    }
                    buf
                }
                other => bail!("unsupported ZIP compression method {}", other),
            };

            if out.len() != uncomp_size {
                bail!(
                    "ZIP entry '{}' size mismatch: expected {}, got {}",
                    entry_name,
                    uncomp_size,
                    out.len()
                );
            }
            let mut crc = Crc::new();
            crc.update(&out);
            if crc.sum() != expected_crc {
                bail!(
                    "ZIP entry '{}' CRC-32 mismatch (expected {:08x}, got {:08x})",
                    entry_name,
                    expected_crc,
                    crc.sum()
                );
            }
            return Ok(out);
        }

        cur = next_cur;
    }

    bail!("'{}' not found in ZIP archive", target_filename)
}

/// Extract a single regular file matching basename `target_filename` from a `.tar.gz` archive,
/// enforcing strict stream and file size ceilings.
pub fn extract_file_from_tar_gz(
    tgz_bytes: &[u8],
    target_filename: &str,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    let mut reader = GzDecoder::new(tgz_bytes).take(MAX_TAR_STREAM_BYTES);
    let mut hdr = [0u8; 512];
    let mut long_name: Option<String> = None;

    loop {
        let mut read_so_far = 0usize;
        while read_so_far < 512 {
            let n = reader.read(&mut hdr[read_so_far..])?;
            if n == 0 {
                if read_so_far == 0 {
                    bail!("'{}' not found in tar.gz archive", target_filename);
                }
                bail!("truncated TAR header in tar.gz archive");
            }
            read_so_far += n;
        }
        if hdr.iter().all(|&b| b == 0) {
            bail!("'{}' not found in tar.gz archive", target_filename);
        }

        let size = parse_tar_octal(&hdr[124..136])
            .ok_or_else(|| anyhow!("invalid TAR entry size field"))?;
        let typeflag = hdr[156];

        let raw_name = parse_tar_cstr(&hdr[0..100]);
        let prefix = parse_tar_cstr(&hdr[345..500]);
        let full_name = if let Some(ln) = long_name.take() {
            ln
        } else if prefix.is_empty() {
            raw_name
        } else {
            format!("{}/{}", prefix, raw_name)
        };

        let padded_len = size
            .checked_add(511)
            .map(|v| v & !511)
            .ok_or_else(|| anyhow!("TAR entry size overflow"))?;

        if typeflag == b'L' && size <= 8192 {
            let mut name_buf = vec![0u8; size as usize];
            reader.read_exact(&mut name_buf)?;
            skip_exact(&mut reader, padded_len - size)?;
            long_name = Some(parse_tar_cstr(&name_buf));
            continue;
        }

        let is_regular = typeflag == b'0' || typeflag == 0;
        let safe_path = !full_name
            .split('/')
            .any(|seg| seg == ".." || seg.contains('\\') || seg.contains(':'));
        let basename = full_name.rsplit('/').next().unwrap_or("");

        if is_regular && safe_path && basename == target_filename {
            if size as usize > max_bytes {
                bail!(
                    "TAR entry '{}' ({} bytes) exceeds safety limit ({} bytes)",
                    full_name,
                    size,
                    max_bytes
                );
            }
            let mut out = vec![0u8; size as usize];
            reader
                .read_exact(&mut out)
                .with_context(|| format!("reading TAR entry '{}'", full_name))?;
            return Ok(out);
        }

        skip_exact(&mut reader, padded_len)?;
    }
}

fn parse_tar_cstr(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).to_string()
}

fn parse_tar_octal(bytes: &[u8]) -> Option<u64> {
    let s = parse_tar_cstr(bytes);
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Some(0);
    }
    u64::from_str_radix(trimmed, 8).ok()
}

fn skip_exact(reader: &mut impl Read, mut count: u64) -> Result<()> {
    let mut scratch = [0u8; 4096];
    while count > 0 {
        let chunk = (count as usize).min(scratch.len());
        reader.read_exact(&mut scratch[..chunk])?;
        count -= chunk as u64;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Windows Authenticode verification via WinVerifyTrust + embedded signer pin
// ---------------------------------------------------------------------------

#[cfg(windows)]
pub fn verify_windows_authenticode(candidate: &Path, current_exe: Option<&Path>) -> Result<()> {
    win_auth::verify_file_trust(candidate)?;

    // If the currently running binary is itself Authenticode-signed, require the new release
    // to share the same signer certificate display name so a different publisher can never swap it.
    if let Some(cur) = current_exe {
        if win_auth::verify_file_trust(cur).is_ok() {
            let cur_subjects = win_auth::embedded_cert_subjects(cur);
            let new_subjects = win_auth::embedded_cert_subjects(candidate);
            if !cur_subjects.is_empty() {
                let matched = cur_subjects.iter().any(|s| {
                    !s.contains("Microsoft") && new_subjects.iter().any(|n| n == s)
                });
                if !matched {
                    bail!(
                        "downloaded binary publisher does not match currently installed signed binary"
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(windows)]
mod win_auth {
    use super::*;
    use std::ffi::c_void;

    #[repr(C)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const WINTRUST_ACTION_GENERIC_VERIFY_V2: Guid = Guid {
        data1: 0x00AA_C56B,
        data2: 0xCD44,
        data3: 0x11D0,
        data4: [0x8C, 0xC2, 0x00, 0xC0, 0x4F, 0xC2, 0x95, 0xEE],
    };

    const WTD_UI_NONE: u32 = 2;
    const WTD_REVOKE_WHOLECHAIN: u32 = 1;
    const WTD_CHOICE_FILE: u32 = 1;
    const WTD_STATEACTION_VERIFY: u32 = 1;
    const WTD_STATEACTION_CLOSE: u32 = 2;

    const CERT_QUERY_OBJECT_FILE: u32 = 1;
    const CERT_QUERY_CONTENT_FLAG_PKCS7_SIGNED_EMBED: u32 = 1 << 10;
    const CERT_QUERY_FORMAT_FLAG_BINARY: u32 = 1 << 1;
    const CERT_NAME_SIMPLE_DISPLAY_TYPE: u32 = 4;

    #[repr(C)]
    struct WinTrustFileInfo {
        cb_struct: u32,
        pcwsz_file_path: *const u16,
        h_file: *mut c_void,
        pg_known_subject: *const Guid,
    }

    #[repr(C)]
    struct WinTrustData {
        cb_struct: u32,
        p_policy_callback_data: *mut c_void,
        p_sip_client_data: *mut c_void,
        dw_ui_choice: u32,
        fdw_revocation_checks: u32,
        dw_union_choice: u32,
        p_file: *mut WinTrustFileInfo,
        dw_state_action: u32,
        h_wvt_state_data: *mut c_void,
        pwsz_url_reference: *const u16,
        dw_prov_flags: u32,
        dw_ui_context: u32,
        p_signature_settings: *mut c_void,
    }

    #[link(name = "wintrust")]
    extern "system" {
        fn WinVerifyTrust(
            hwnd: *mut c_void,
            pg_action_id: *mut Guid,
            p_wvt_data: *mut c_void,
        ) -> i32;
    }

    #[link(name = "crypt32")]
    extern "system" {
        fn CryptQueryObject(
            dw_object_type: u32,
            pv_object: *const c_void,
            dw_expected_content_type_flags: u32,
            dw_expected_format_type_flags: u32,
            dw_flags: u32,
            pdw_msg_and_cert_encoding_type: *mut u32,
            pdw_content_type: *mut u32,
            pdw_format_type: *mut u32,
            ph_cert_store: *mut *mut c_void,
            ph_msg: *mut *mut c_void,
            ppv_context: *mut *mut c_void,
        ) -> i32;
        fn CertEnumCertificatesInStore(
            h_cert_store: *mut c_void,
            p_prev_cert_context: *const c_void,
        ) -> *const c_void;
        fn CertGetNameStringW(
            p_cert_context: *const c_void,
            dw_type: u32,
            dw_flags: u32,
            pv_type_para: *const c_void,
            psz_name_string: *mut u16,
            cch_name_string: u32,
        ) -> u32;
        fn CertCloseStore(h_cert_store: *mut c_void, dw_flags: u32) -> i32;
        fn CryptMsgClose(h_crypt_msg: *mut c_void) -> i32;
    }

    fn path_to_wide_null(path: &Path) -> Vec<u16> {
        use std::os::windows::ffi::OsStrExt;
        path.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    pub fn verify_file_trust(path: &Path) -> Result<()> {
        let wide = path_to_wide_null(path);
        let mut file_info = WinTrustFileInfo {
            cb_struct: std::mem::size_of::<WinTrustFileInfo>() as u32,
            pcwsz_file_path: wide.as_ptr(),
            h_file: std::ptr::null_mut(),
            pg_known_subject: std::ptr::null(),
        };
        let mut action_id = WINTRUST_ACTION_GENERIC_VERIFY_V2;
        let mut trust_data = WinTrustData {
            cb_struct: std::mem::size_of::<WinTrustData>() as u32,
            p_policy_callback_data: std::ptr::null_mut(),
            p_sip_client_data: std::ptr::null_mut(),
            dw_ui_choice: WTD_UI_NONE,
            fdw_revocation_checks: WTD_REVOKE_WHOLECHAIN,
            dw_union_choice: WTD_CHOICE_FILE,
            p_file: &mut file_info,
            dw_state_action: WTD_STATEACTION_VERIFY,
            h_wvt_state_data: std::ptr::null_mut(),
            pwsz_url_reference: std::ptr::null(),
            dw_prov_flags: 0,
            dw_ui_context: 0,
            p_signature_settings: std::ptr::null_mut(),
        };

        let status = unsafe {
            WinVerifyTrust(
                (-1isize) as *mut c_void, // INVALID_HANDLE_VALUE => no UI
                &mut action_id,
                (&mut trust_data as *mut WinTrustData) as *mut c_void,
            )
        };

        // Always close WinVerifyTrust state data to release kernel/crypto handles.
        trust_data.dw_state_action = WTD_STATEACTION_CLOSE;
        let _ = unsafe {
            WinVerifyTrust(
                (-1isize) as *mut c_void,
                &mut action_id,
                (&mut trust_data as *mut WinTrustData) as *mut c_void,
            )
        };

        if status != 0 {
            bail!(
                "WinVerifyTrust rejected '{}' (HRESULT 0x{:08X})",
                path.display(),
                status as u32
            );
        }
        Ok(())
    }

    pub fn embedded_cert_subjects(path: &Path) -> Vec<String> {
        let wide = path_to_wide_null(path);
        let mut store: *mut c_void = std::ptr::null_mut();
        let mut msg: *mut c_void = std::ptr::null_mut();
        let ok = unsafe {
            CryptQueryObject(
                CERT_QUERY_OBJECT_FILE,
                wide.as_ptr() as *const c_void,
                CERT_QUERY_CONTENT_FLAG_PKCS7_SIGNED_EMBED,
                CERT_QUERY_FORMAT_FLAG_BINARY,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut store,
                &mut msg,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 || store.is_null() {
            if !msg.is_null() {
                unsafe {
                    CryptMsgClose(msg);
                }
            }
            return Vec::new();
        }

        let mut subjects = Vec::new();
        let mut cur: *const c_void = std::ptr::null();
        loop {
            cur = unsafe { CertEnumCertificatesInStore(store, cur) };
            if cur.is_null() {
                break;
            }
            let needed = unsafe {
                CertGetNameStringW(
                    cur,
                    CERT_NAME_SIMPLE_DISPLAY_TYPE,
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                )
            };
            if needed > 1 && needed < 4096 {
                let mut buf = vec![0u16; needed as usize];
                let written = unsafe {
                    CertGetNameStringW(
                        cur,
                        CERT_NAME_SIMPLE_DISPLAY_TYPE,
                        0,
                        std::ptr::null(),
                        buf.as_mut_ptr(),
                        needed,
                    )
                };
                if written > 1 {
                    let s = String::from_utf16_lossy(&buf[..(written as usize - 1)]);
                    if !s.trim().is_empty() && !subjects.contains(&s) {
                        subjects.push(s);
                    }
                }
            }
        }
        // `CertEnumCertificatesInStore` freed the previous context when returning NULL.
        unsafe {
            CertCloseStore(store, 0);
            if !msg.is_null() {
                CryptMsgClose(msg);
            }
        }
        subjects
    }
}
