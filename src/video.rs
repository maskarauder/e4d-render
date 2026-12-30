use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};

pub struct VideoEncoder {
    child: Option<Child>,
    stdin: Option<BufWriter<ChildStdin>>,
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
                cmd.arg("-i").arg(game);
                cmd.arg("-i").arg(voice);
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
                cmd.arg("-i").arg(game);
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
                cmd.arg("-i").arg(voice);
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
        cmd.arg(output)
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

        Ok(Self {
            child: Some(child),
            stdin: Some(BufWriter::with_capacity(width * height * 3, stdin)),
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
        if let Some(child) = self.child.take() {
            let out = child.wait_with_output().context("waiting for ffmpeg")?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                bail!("ffmpeg exited with {}: {}", out.status, err.trim());
            }
        }
        Ok(())
    }

    pub fn abort(mut self) {
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for VideoEncoder {
    fn drop(&mut self) {
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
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
        .arg(image_path)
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
    let expected = width * height * 3;
    if out.stdout.len() < expected {
        bail!(
            "decoded thumbnail buffer too small: got {} bytes, expected {}",
            out.stdout.len(),
            expected
        );
    }
    Ok(out.stdout[..expected].to_vec())
}
