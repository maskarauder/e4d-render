use anyhow::{bail, Context, Result};
use std::borrow::Cow;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::thread::JoinHandle;

const MAX_STDERR_CAPTURE_BYTES: usize = 16 * 1024;

/// Guard relative paths beginning with `-` so FFmpeg never misinterprets a filename as an option.
fn sanitize_ffmpeg_path(path: &Path) -> Cow<'_, Path> {
    if path.is_relative() {
        if let Some(s) = path.to_str() {
            if s.starts_with('-') {
                return Cow::Owned(PathBuf::from(format!("./{}", s)));
            }
        }
    }
    Cow::Borrowed(path)
}

fn spawn_stderr_drain(mut stderr: impl Read + Send + 'static) -> JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut captured = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            match stderr.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let rem = MAX_STDERR_CAPTURE_BYTES.saturating_sub(captured.len());
                    if rem > 0 {
                        captured.extend_from_slice(&buf[..n.min(rem)]);
                    }
                }
            }
        }
        captured
    })
}

pub struct VideoEncoder {
    child: Option<Child>,
    stdin: Option<BufWriter<ChildStdin>>,
    stderr_thread: Option<JoinHandle<Vec<u8>>>,
}

impl VideoEncoder {
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        ffmpeg_bin: &str,
        output: &Path,
        width: usize,
        height: usize,
        fps: u32,
        crf: u8,
        preset: &str,
        threads: Option<usize>,
        game_audio_wav: Option<&Path>,
        voice_audio: Option<&Path>,
        low_priority: bool,
    ) -> Result<Self> {
        if width == 0 || height == 0 || fps == 0 {
            bail!("invalid video encoder parameters: {}x{}@{}fps", width, height, fps);
        }
        let frame_bytes = width
            .checked_mul(height)
            .and_then(|px| px.checked_mul(3))
            .context("video frame buffer size overflow")?;

        if let Some(parent) = output.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut cmd = Command::new(ffmpeg_bin);
        crate::platform::configure_child_command(&mut cmd, low_priority);
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{}x{}", width, height),
            "-r",
            &fps.to_string(),
            "-i",
            "-",
        ]);

        match (game_audio_wav, voice_audio) {
            (Some(game), Some(voice)) => {
                cmd.arg("-i").arg(sanitize_ffmpeg_path(game).as_ref());
                cmd.arg("-i").arg(sanitize_ffmpeg_path(voice).as_ref());
                cmd.args([
                    "-filter_complex",
                    "[1:a]volume=0.55[g];[2:a]volume=1.0[v];[g][v]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]",
                    "-map",
                    "0:v",
                    "-map",
                    "[aout]",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "112k",
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                ]);
            }
            (Some(game), None) => {
                cmd.arg("-i").arg(sanitize_ffmpeg_path(game).as_ref());
                cmd.args([
                    "-map",
                    "0:v",
                    "-map",
                    "1:a",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "96k",
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    "-shortest",
                ]);
            }
            (None, Some(voice)) => {
                cmd.arg("-i").arg(sanitize_ffmpeg_path(voice).as_ref());
                cmd.args([
                    "-map",
                    "0:v",
                    "-map",
                    "1:a",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "96k",
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    "-shortest",
                ]);
            }
            (None, None) => {}
        }

        cmd.args([
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            &crf.to_string(),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]);
        if let Some(t) = threads {
            cmd.args(["-threads", &t.to_string()]);
        }
        cmd.arg(sanitize_ffmpeg_path(output).as_ref())
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawning ffmpeg binary '{}'", ffmpeg_bin))?;
        let stdin = child
            .stdin
            .take()
            .context("capturing ffmpeg stdin pipe")?;
        // Drain stderr continuously on a tiny background thread so FFmpeg can never
        // deadlock if stderr warnings exceed the OS pipe buffer mid-encode.
        let stderr_thread = child.stderr.take().map(spawn_stderr_drain);

        Ok(Self {
            child: Some(child),
            stdin: Some(BufWriter::with_capacity(frame_bytes, stdin)),
            stderr_thread,
        })
    }

    pub fn write_frame(&mut self, rgb: &[u8]) -> Result<()> {
        if let Some(ref mut w) = self.stdin {
            w.write_all(rgb).context("writing frame to ffmpeg stdin")?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        if let Some(mut w) = self.stdin.take() {
            w.flush().context("flushing ffmpeg stdin")?;
        }
        if let Some(mut child) = self.child.take() {
            let status = child.wait().context("waiting for ffmpeg")?;
            let stderr_bytes = self
                .stderr_thread
                .take()
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            if !status.success() {
                let err = String::from_utf8_lossy(&stderr_bytes);
                bail!("ffmpeg exited with {}: {}", status, err.trim());
            }
        }
        Ok(())
    }

    pub fn abort(mut self) {
        self.cleanup_child();
    }

    fn cleanup_child(&mut self) {
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(h) = self.stderr_thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for VideoEncoder {
    fn drop(&mut self) {
        self.cleanup_child();
    }
}

pub fn save_png(path: &Path, width: usize, height: usize, rgb: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let w = BufWriter::new(file);
    let mut enc = png::Encoder::new(w, width as u32, height as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header()?;
    writer.write_image_data(rgb)?;
    Ok(())
}

/// Decode any FFmpeg-supported image (PNG, JPEG, WebP) and fit it cleanly into `width x height`
/// `rgb24` bytes (preserving aspect ratio with dark `#0e0e10` padding so no HUD edges are cropped).
/// Used to inject Dink's screenshot as Frame 0 of the MP4 so Discord displays it as the video poster thumbnail.
pub fn decode_thumbnail_rgb24(
    ffmpeg_bin: &str,
    image_path: &Path,
    width: usize,
    height: usize,
    low_priority: bool,
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        bail!("invalid thumbnail target dimensions {}x{}", width, height);
    }
    let expected = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(3))
        .context("thumbnail RGB buffer size overflow")?;
    let filter = format!(
        "scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=#0e0e10",
        w = width,
        h = height
    );
    let mut cmd = Command::new(ffmpeg_bin);
    crate::platform::configure_child_command(&mut cmd, low_priority);
    let out = cmd
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
        ])
        .arg(sanitize_ffmpeg_path(image_path).as_ref())
        .args([
            "-frames:v",
            "1",
            "-vf",
            &filter,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .with_context(|| format!("decoding thumbnail image {}", image_path.display()))?;

    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        bail!("ffmpeg thumbnail decode failed ({}): {}", out.status, err.trim());
    }
    if out.stdout.len() < expected {
        bail!(
            "decoded thumbnail buffer too small: got {} bytes, expected {}",
            out.stdout.len(),
            expected
        );
    }
    Ok(out.stdout[..expected].to_vec())
}
