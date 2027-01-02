use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use e4d_render::autostart::{autostart_status, disable_autostart, enable_autostart};
use e4d_render::config::{
    generate_route_token, hash_token_hex, validate_discord_webhook_url, write_private_config,
    LocalWatchConfig, RouteConfig, ServiceConfig,
};
use e4d_render::e4d::Recording;
use e4d_render::graphics::{
    describe_detected_runelite_graphics, ColorBlindMode, DaylightCycleMode, GraphicsConfig,
    GraphicsMode, RoofMode, SeasonalTheme,
};
use e4d_render::platform::{
    default_desktop_data_dir, default_runelite_clips_dir, detach_background_console_if_needed,
    discover_ffmpeg_binary, ffmpeg_install_hint, launched_in_own_console, write_private_text_file,
};
use e4d_render::scene::{CameraConfig, CameraMode};
use e4d_render::updater::{
    check_and_apply_update, check_latest_release, cleanup_stale_old_binary,
    relaunch_updated_binary, UpdateOutcome, SKIP_UPDATE_ENV,
};
use e4d_render::worker::{check_cache_dir_writable, check_ffmpeg_available};
use e4d_render::{render_e4d_to_mp4, resolve_resolution_preset, RenderOptions, TrimMode};

#[derive(Parser)]
#[command(
    name = "e4d-render",
    version,
    about = "Headless OSRS .e4d 3D replay renderer and Dink Discord webhook relay"
)]
struct Cli {
    /// Subcommand to run (defaults to `quickstart` when launched with no arguments, e.g. double-clicking the executable)
    #[command(subcommand)]
    cmd: Option<Commands>,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliCameraMode {
    /// Follow the player's recorded osrs.camera (falls back to follow if absent)
    Recorded,
    /// Third-person camera tracking the player at a fixed yaw/pitch/distance
    Follow,
    /// Slowly orbiting cinematic camera around the player
    Orbit,
    /// High-angle isometric tactical view
    Isometric,
}

impl From<CliCameraMode> for CameraMode {
    fn from(m: CliCameraMode) -> Self {
        match m {
            CliCameraMode::Recorded => CameraMode::Recorded,
            CliCameraMode::Follow => CameraMode::Follow,
            CliCameraMode::Orbit => CameraMode::Orbit,
            CliCameraMode::Isometric => CameraMode::Isometric,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliTrimMode {
    /// Keep from --start up to --start + --duration
    Start,
    /// Keep the final --duration seconds of the clip (preserves deaths/drops at the end)
    Tail,
    /// Anchor around the recording's clip_at_s trigger timestamp
    AroundTrigger,
}

impl From<CliTrimMode> for TrimMode {
    fn from(m: CliTrimMode) -> Self {
        match m {
            CliTrimMode::Start => TrimMode::Start,
            CliTrimMode::Tail => TrimMode::Tail,
            CliTrimMode::AroundTrigger => TrimMode::AroundTrigger,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliAutostartAction {
    /// Register e4d-render to start automatically in the background on login
    Enable,
    /// Remove login autostart registration and opt out in config.json
    Disable,
    /// Show current login autostart registration status
    Status,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliGraphicsMode {
    Auto,
    Vanilla,
    Gpu,
    #[value(name = "117hd", alias = "hd117", alias = "hd")]
    Hd117,
}

impl From<CliGraphicsMode> for GraphicsMode {
    fn from(m: CliGraphicsMode) -> Self {
        match m {
            CliGraphicsMode::Auto => GraphicsMode::Auto,
            CliGraphicsMode::Vanilla => GraphicsMode::Vanilla,
            CliGraphicsMode::Gpu => GraphicsMode::Gpu,
            CliGraphicsMode::Hd117 => GraphicsMode::Hd117,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliSeason {
    Auto,
    Summer,
    Autumn,
    Winter,
}

impl From<CliSeason> for SeasonalTheme {
    fn from(s: CliSeason) -> Self {
        match s {
            CliSeason::Auto => SeasonalTheme::Automatic,
            CliSeason::Summer => SeasonalTheme::Summer,
            CliSeason::Autumn => SeasonalTheme::Autumn,
            CliSeason::Winter => SeasonalTheme::Winter,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliDaylight {
    Off,
    Default,
    RealTime,
    Dawn,
    Sunrise,
    Day,
    Sunset,
    Dusk,
    Night,
}

impl From<CliDaylight> for DaylightCycleMode {
    fn from(d: CliDaylight) -> Self {
        match d {
            CliDaylight::Off => DaylightCycleMode::Off,
            CliDaylight::Default => DaylightCycleMode::Default,
            CliDaylight::RealTime => DaylightCycleMode::RealTime,
            CliDaylight::Dawn => DaylightCycleMode::Dawn,
            CliDaylight::Sunrise => DaylightCycleMode::Sunrise,
            CliDaylight::Day => DaylightCycleMode::Day,
            CliDaylight::Sunset => DaylightCycleMode::Sunset,
            CliDaylight::Dusk => DaylightCycleMode::Dusk,
            CliDaylight::Night => DaylightCycleMode::Night,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliColorBlind {
    None,
    Protanope,
    Deuteranope,
    Tritanope,
}

impl From<CliColorBlind> for ColorBlindMode {
    fn from(c: CliColorBlind) -> Self {
        match c {
            CliColorBlind::None => ColorBlindMode::None,
            CliColorBlind::Protanope => ColorBlindMode::Protanope,
            CliColorBlind::Deuteranope => ColorBlindMode::Deuteranope,
            CliColorBlind::Tritanope => ColorBlindMode::Tritanope,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliRoofMode {
    /// Mirror local OSRS in-game roof setting (preferences.dat) + RuneLite Roof Removal plugin
    Auto,
    /// Always hide roofs and upper floors above the player's plane
    Hide,
    /// Selectively hide roofs when indoors or blocking the camera view
    Selective,
    /// Always show upper floors and roofs
    Show,
}

impl From<CliRoofMode> for RoofMode {
    fn from(r: CliRoofMode) -> Self {
        match r {
            CliRoofMode::Auto => RoofMode::Auto,
            CliRoofMode::Hide => RoofMode::Hide,
            CliRoofMode::Selective => RoofMode::Selective,
            CliRoofMode::Show => RoofMode::Show,
        }
    }
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// Inspect an .e4d file's header, duration, terrain, actors, cameras, and clip metadata
    Inspect {
        /// Path to the .e4d file
        input: PathBuf,
    },
    /// Render an .e4d file directly to an H.264 MP4 via OpenRS2 + software 3D rasterizer + FFmpeg
    Render {
        /// Path to the .e4d file
        input: PathBuf,
        /// Output MP4 path
        #[arg(short, long)]
        output: PathBuf,
        /// Directory for cached OpenRS2 groups
        #[arg(long, default_value = ".e4d-cache")]
        cache_dir: PathBuf,
        /// Named resolution preset: fixed-raw (512x334), fixed (768x504), 540p (960x540), 720p (1280x720)
        #[arg(long)]
        res: Option<String>,
        /// Output video width (must be even; overridden by --res if set)
        #[arg(long, default_value_t = 960)]
        width: usize,
        /// Output video height (must be even; overridden by --res if set)
        #[arg(long, default_value_t = 540)]
        height: usize,
        /// Output video frames per second
        #[arg(long, default_value_t = 30)]
        fps: u32,
        /// Start time offset in seconds (used when --trim-mode start)
        #[arg(long, default_value_t = 0.0)]
        start: f64,
        /// Optional maximum clip duration in seconds
        #[arg(long)]
        duration: Option<f64>,
        /// How to trim clips longer than --duration
        #[arg(long, value_enum, default_value_t = CliTrimMode::Start)]
        trim_mode: CliTrimMode,
        /// Camera mode
        #[arg(long, value_enum, default_value_t = CliCameraMode::Recorded)]
        camera: CliCameraMode,
        /// Yaw in degrees for follow/orbit camera modes
        #[arg(long, default_value_t = 215.0)]
        yaw: f32,
        /// Pitch in degrees for follow/orbit camera modes
        #[arg(long, default_value_t = 38.0)]
        pitch: f32,
        /// Distance in tiles for follow/orbit/isometric camera modes
        #[arg(long, default_value_t = 13.0)]
        distance: f32,
        /// Orbit speed in degrees/sec for orbit mode
        #[arg(long, default_value_t = 12.0)]
        orbit_speed: f32,
        /// x264 CRF quality (lower = sharper/larger; 20-23 is ideal for Discord <10 MB)
        #[arg(long, default_value_t = 20)]
        crf: u8,
        /// x264 speed preset (ultrafast, superfast, veryfast, faster, fast, medium)
        #[arg(long, default_value = "veryfast")]
        preset: String,
        /// Cap worker threads (useful on small VPS instances)
        #[arg(long)]
        threads: Option<usize>,
        /// Path to ffmpeg executable
        #[arg(long, default_value = "ffmpeg")]
        ffmpeg: String,
        /// Hide HUD / OSRS widget overlays
        #[arg(long)]
        no_hud: bool,
        /// Disable synthesized OSRS game sound effects
        #[arg(long)]
        no_audio: bool,
        /// Exclude embedded `osrs.microphone` voice audio recorded in the .e4d file
        #[arg(long)]
        no_voice: bool,
        /// Optional external voice/mic audio track (.ogg/.opus/.wav/.mp3/.m4a) to mix over game sounds
        #[arg(long)]
        voice: Option<PathBuf>,
        /// Optional image (.png/.jpg/.webp) prepended as Frame 0 so Discord uses it as the video thumbnail
        #[arg(long)]
        thumbnail: Option<PathBuf>,
        /// Override OpenRS2 cache ID instead of matching header revision
        #[arg(long)]
        cache_id: Option<u32>,
        /// Also dump a single PNG frame at the given timestamp (seconds)
        #[arg(long)]
        dump_png: Option<PathBuf>,
        /// Timestamp in seconds for --dump-png (defaults to clip trigger time or midpoint)
        #[arg(long)]
        dump_time: Option<f64>,
        /// Read and apply your active RuneLite GPU / 117 HD settings (day/night, seasons, lighting & fog)
        #[arg(long)]
        use_graphics_settings: bool,
        /// Graphics renderer mode override (auto, vanilla, gpu, 117hd)
        #[arg(long, value_enum)]
        graphics_mode: Option<CliGraphicsMode>,
        /// 117 HD seasonal theme override (auto, summer, autumn, winter)
        #[arg(long, value_enum)]
        season: Option<CliSeason>,
        /// 117 HD daylight cycle override (off, default, real-time, dawn, sunrise, day, sunset, dusk, night)
        #[arg(long, value_enum)]
        daylight: Option<CliDaylight>,
        /// Fog depth override (0..100)
        #[arg(long)]
        fog_depth: Option<u32>,
        /// Draw distance override in tiles (25..184)
        #[arg(long)]
        draw_distance: Option<u32>,
        /// Apply colorblind compensation filter (none, protanope, deuteranope, tritanope)
        #[arg(long, value_enum)]
        colorblind: Option<CliColorBlind>,
        /// Roof visibility override (auto copies OSRS preferences.dat / RuneLite Roof Removal; hide; selective; show)
        #[arg(long, value_enum, default_value_t = CliRoofMode::Auto)]
        roofs: CliRoofMode,
    },
    /// Initialize a new private service configuration with a freshly generated SHA-256 route token
    Init {
        /// Destination path for the private JSON config (refuses to overwrite existing files)
        #[arg(long, default_value = "e4d-render-private/config.json")]
        config: PathBuf,
        /// Initial route identifier (e.g., clan-drops)
        #[arg(long, default_value = "default")]
        route_id: String,
        /// Target Discord webhook URL (https://discord.com/api/webhooks/<id>/<token>)
        #[arg(long)]
        discord_webhook: String,
        /// Public base URL (for printing the ready-to-paste Dink webhook URL)
        #[arg(long, default_value = "https://clips.example.com")]
        public_url: String,
        /// Loopback listen address (intended for Caddy / reverse proxy)
        #[arg(long, default_value = "127.0.0.1:8092")]
        listen: String,
        /// OpenRS2 disk cache directory
        #[arg(long, default_value = "/var/lib/e4d-render/cache")]
        cache_dir: String,
        /// Allow loopback HTTP upstream URLs for local testing only
        #[arg(long)]
        allow_insecure_upstream: bool,
    },
    /// Add a new route with a freshly generated token to an existing service configuration
    RouteAdd {
        /// Path to existing private service config
        #[arg(long)]
        config: PathBuf,
        /// Unique route identifier
        #[arg(long)]
        route_id: String,
        /// Target Discord webhook URL
        #[arg(long)]
        discord_webhook: String,
        /// Public base URL (for printing the ready-to-paste Dink webhook URL)
        #[arg(long, default_value = "https://clips.example.com")]
        public_url: String,
    },
    /// Validate configuration, route hashes, Discord allowlist, FFmpeg binary, and cache directory
    Check {
        /// Path to private service config
        #[arg(long)]
        config: PathBuf,
        /// Optional override for cache directory check
        #[arg(long)]
        cache_dir: Option<PathBuf>,
    },
    /// Run the HTTP Dink webhook relay and headless .e4d render worker pool
    Serve {
        /// Path to private service config
        #[arg(long)]
        config: PathBuf,
        /// Optional override for listen address (e.g., 127.0.0.1:8092)
        #[arg(long)]
        listen: Option<String>,
        /// Optional override for OpenRS2 cache directory
        #[arg(long)]
        cache_dir: Option<String>,
        /// Optional override for local RuneLite 3d-recorder clips directory to auto-pair with stock Dink webhooks
        #[arg(long)]
        watch_dir: Option<String>,
        /// Emit JSON-formatted structured logs (recommended under systemd / cloud log collectors)
        #[arg(long)]
        json_logs: bool,
    },
    /// Zero-config local desktop setup & launcher for running alongside RuneLite (Windows & macOS)
    Quickstart {
        /// Optional path for the private local config (defaults to per-user app data dir)
        #[arg(long)]
        config: Option<PathBuf>,
        /// Target Discord webhook URL (or set E4D_DISCORD_WEBHOOK; prompted interactively if omitted on first run)
        #[arg(long)]
        discord_webhook: Option<String>,
        /// Localhost port to listen on (default: 8092; preserves saved port on subsequent runs)
        #[arg(long)]
        port: Option<u16>,
        /// Override RuneLite 3d-recorder clips folder for automatic stock-Dink clip pairing
        #[arg(long)]
        watch_dir: Option<PathBuf>,
        /// Disable local 3d-recorder folder auto-pairing
        #[arg(long)]
        no_watch: bool,
        /// Seconds to wait for 3d-recorder to flush a clip after Dink fires (default: 10)
        #[arg(long)]
        watch_wait_secs: Option<u64>,
        /// Optional path to ffmpeg executable (auto-detects bundled ffmpeg & Homebrew by default)
        #[arg(long)]
        ffmpeg: Option<String>,
        /// CPU render threads per clip (default: 2 to keep RuneLite smooth)
        #[arg(long)]
        threads: Option<usize>,
        /// Regenerate a fresh local route token even if config already exists
        #[arg(long)]
        reset_token: bool,
        /// Create/show configuration and Dink URL, then exit without starting the HTTP server
        #[arg(long)]
        setup_only: bool,
        /// Opt out of auto-starting e4d-render when you sign in to your PC
        #[arg(long)]
        no_autostart: bool,
        /// Opt out of checking for and installing signed GitHub Releases automatically on restart
        #[arg(long)]
        no_autoupdate: bool,
        /// Enable RuneLite GPU / 117 HD visual settings (day/night cycle, seasonal themes, atmospheric lighting & fog; may use more CPU)
        #[arg(long, conflicts_with = "no_graphics_settings")]
        use_graphics_settings: bool,
        /// Disable RuneLite GPU / 117 HD visual settings and use classic OSRS software rendering
        #[arg(long, conflicts_with = "use_graphics_settings")]
        no_graphics_settings: bool,
        /// Run quietly in the background (hides the console window at Windows login and logs to e4d-render.log)
        #[arg(long)]
        background: bool,
        /// Allow loopback HTTP upstream URLs (local testing only)
        #[arg(long)]
        allow_insecure_upstream: bool,
    },
    /// Enable, disable, or inspect automatic startup when you sign in to your PC
    Autostart {
        /// Action to perform (enable, disable, or status)
        #[arg(value_enum)]
        action: CliAutostartAction,
        /// Optional path to private local config (defaults to per-user app data dir)
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Check for and install the latest signed e4d-render release from GitHub
    Update {
        /// Only check whether a newer release is available without downloading or installing it
        #[arg(long)]
        check: bool,
    },
}

fn main() -> Result<()> {
    cleanup_stale_old_binary();
    let cli = Cli::parse();
    let Some(cmd) = cli.cmd else {
        let res = run_quickstart(QuickstartArgs::default());
        if let Err(err) = res {
            if launched_in_own_console() {
                eprintln!("\nError: {:#}\n", err);
                pause_own_console();
                std::process::exit(1);
            }
            return Err(err);
        }
        return Ok(());
    };
    match cmd {
        Commands::Inspect { input } => {
            let rec = Recording::load(&input)?;
            println!("File:       {}", input.display());
            println!("Player:     {}", rec.player_name);
            println!("Place:      {}", rec.place_id);
            println!("Revision:   {}", rec.revision);
            println!("Duration:   {:.2}s", rec.duration);
            if let Some(ref title) = rec.clip_title {
                println!(
                    "Clip:       {} (reason={:?}, at={:?}s)",
                    title, rec.clip_reason, rec.clip_at_s
                );
            }
            let total_tiles: usize = rec.scenes.iter().map(|s| s.terrain.tiles.len()).sum();
            let total_heights: usize = rec.scenes.iter().map(|s| s.terrain.heights.len()).sum();
            let total_bridges: usize = rec.scenes.iter().map(|s| s.terrain.bridges.len()).sum();
            let total_objects: usize = rec.scenes.iter().map(|s| s.objects.len()).sum();
            let total_boats: usize = rec
                .scenes
                .iter()
                .map(|s| s.boats.values().map(|v| v.len()).sum::<usize>())
                .sum();
            let total_actors: usize = rec.scenes.iter().map(|s| s.actors.len()).sum();
            let total_projectiles: usize = rec.scenes.iter().map(|s| s.projectiles.len()).sum();
            let total_graphics: usize = rec.scenes.iter().map(|s| s.graphics.len()).sum();
            let total_ground_items: usize = rec.scenes.iter().map(|s| s.ground_items.len()).sum();
            let total_hits: usize = rec.scenes.iter().map(|s| s.hits.len()).sum();
            let voice_s: f64 = rec
                .voice_chunks
                .iter()
                .map(|c| c.pcm.len() as f64 / e4d_render::e4d::VOICE_SAMPLE_RATE as f64)
                .fold(0.0, |a, b| a + b);
            println!(
                "Scenes:     {} scene(s), {} ground tiles, {} height corners, {} bridges, {} boats, {} scenery tracks",
                rec.scenes.len(),
                total_tiles,
                total_heights,
                total_bridges,
                total_boats,
                total_objects
            );
            println!(
                "Dynamic:    {} actors, {} appearances, {} cameras, {} projectiles, {} floor graphics, {} ground items, {} hitsplats",
                total_actors,
                rec.appearances.len(),
                rec.cameras.len(),
                total_projectiles,
                total_graphics,
                total_ground_items,
                total_hits
            );
            println!(
                "Audio/HUD:  {} sounds, {} voice chunks ({:.1}s), {} widget updates, {} clicks, {} boss HP, {} chat lines",
                rec.sounds.len(),
                rec.voice_chunks.len(),
                voice_s,
                rec.widget_events.len(),
                rec.clicks.len(),
                rec.boss_hp.len(),
                rec.chatbox.len()
            );
        }
        Commands::Render {
            input,
            output,
            cache_dir,
            res,
            width,
            height,
            fps,
            start,
            duration,
            trim_mode,
            camera,
            yaw,
            pitch,
            distance,
            orbit_speed,
            crf,
            preset,
            threads,
            ffmpeg,
            no_hud,
            no_audio,
            no_voice,
            voice,
            thumbnail,
            cache_id,
            dump_png,
            dump_time,
            use_graphics_settings,
            graphics_mode,
            season,
            daylight,
            fog_depth,
            draw_distance,
            colorblind,
            roofs,
        } => {
            let (final_w, final_h) = if let Some(ref name) = res {
                resolve_resolution_preset(name).with_context(|| {
                    format!(
                        "unknown --res preset '{}' (expected: fixed-raw, fixed, 540p, 720p)",
                        name
                    )
                })?
            } else {
                (width & !1, height & !1)
            };

            let dump_frame_png = if let Some(png_path) = dump_png {
                let ts = match dump_time {
                    Some(t) => t,
                    None => {
                        let rec = Recording::load(&input)?;
                        rec.clip_at_s.unwrap_or(rec.duration * 0.5)
                    }
                };
                Some((ts, png_path))
            } else {
                None
            };

            let graphics = GraphicsConfig {
                enabled: use_graphics_settings.then_some(true),
                mode: graphics_mode.map(Into::into).unwrap_or(GraphicsMode::Auto),
                season: season.map(Into::into),
                daylight_cycle: daylight.map(Into::into),
                fog_depth,
                draw_distance,
                colorblind_override: colorblind.map(Into::into),
                roofs: roofs.into(),
                ..GraphicsConfig::default()
            };

            let opts = RenderOptions {
                width: final_w,
                height: final_h,
                fps,
                start_s: start,
                max_duration_s: duration,
                trim_mode: trim_mode.into(),
                camera: CameraConfig {
                    mode: camera.into(),
                    yaw_deg: yaw,
                    pitch_deg: pitch,
                    distance_tiles: distance,
                    fov_deg: 50.0,
                    orbit_deg_per_sec: orbit_speed,
                },
                crf,
                preset,
                threads,
                ffmpeg_bin: discover_ffmpeg_binary(&ffmpeg),
                show_hud: !no_hud,
                enable_audio: !no_audio,
                include_voice: !no_voice,
                voice_audio: voice,
                thumbnail_image: thumbnail,
                cache_id_override: cache_id,
                dump_frame_png,
                deadline: None,
                render_timeout: None,
                low_priority: false,
                graphics,
            };

            let report = render_e4d_to_mp4(&input, &output, &cache_dir, &opts)?;
            let eff_fps =
                report.frames_rendered as f64 / report.render_encode_time.as_secs_f64().max(1e-6);
            let rt_ratio =
                report.clip_duration_s / report.render_encode_time.as_secs_f64().max(1e-6);
            let mb = report.output_bytes as f64 / (1024.0 * 1024.0);

            println!("Rendered:   {}", output.display());
            println!(
                "OpenRS2:    cache #{} (rev {}), fetched {} groups ({:.1} KB)",
                report.cache_id,
                report.cache_revision,
                report.net_requests,
                report.net_bytes as f64 / 1024.0
            );
            println!(
                "Frames:     {} frames ({:.2}s @ {} fps, {}x{})",
                report.frames_rendered, report.clip_duration_s, fps, opts.width, opts.height
            );
            println!(
                "Timings:    parse={:.0}ms  cache={:.0}ms  scene={:.0}ms  render+encode={:.2}s  total={:.2}s",
                report.parse_time.as_secs_f64() * 1000.0,
                report.cache_time.as_secs_f64() * 1000.0,
                report.build_time.as_secs_f64() * 1000.0,
                report.render_encode_time.as_secs_f64(),
                report.total_time.as_secs_f64(),
            );
            println!(
                "Throughput: {:.1} render fps ({:.2}x real-time)",
                eff_fps, rt_ratio
            );
            println!(
                "Output:     {:.2} MB ({})",
                mb,
                if report.output_bytes <= 10 * 1024 * 1024 {
                    "fits Discord 10 MB webhook limit"
                } else {
                    "EXCEEDS Discord 10 MB limit - increase --crf or lower resolution"
                }
            );
        }
        Commands::Init {
            config,
            route_id,
            discord_webhook,
            public_url,
            listen,
            cache_dir,
            allow_insecure_upstream,
        } => {
            validate_discord_webhook_url(&discord_webhook, allow_insecure_upstream)?;
            let raw_token = generate_route_token();
            let token_sha256 = hash_token_hex(&raw_token);

            let cfg = ServiceConfig {
                listen,
                cache_dir,
                allow_insecure_upstream,
                routes: vec![RouteConfig {
                    id: route_id.clone(),
                    token_sha256,
                    discord_webhook_url: discord_webhook,
                    render: None,
                }],
                ..ServiceConfig::default()
            };

            write_private_config(&config, &cfg, false)?;
            let base = public_url.trim_end_matches('/');
            println!("Created private configuration at {}", config.display());
            println!("Route ID:   {}", route_id);
            println!("Dink URL:   {}/v1/dink/{}", base, raw_token);
            println!(
                "Note:       Only the SHA-256 hash is stored in config.json. Save the Dink URL above now."
            );
        }
        Commands::RouteAdd {
            config,
            route_id,
            discord_webhook,
            public_url,
        } => {
            let mut cfg = ServiceConfig::load(&config)?;
            if cfg.routes.iter().any(|r| r.id == route_id) {
                bail!("route '{}' already exists in {}", route_id, config.display());
            }
            validate_discord_webhook_url(&discord_webhook, cfg.allow_insecure_upstream)?;
            let raw_token = generate_route_token();
            let token_sha256 = hash_token_hex(&raw_token);
            cfg.routes.push(RouteConfig {
                id: route_id.clone(),
                token_sha256,
                discord_webhook_url: discord_webhook,
                render: None,
            });
            write_private_config(&config, &cfg, true)?;
            let base = public_url.trim_end_matches('/');
            println!("Added route '{}' to {}", route_id, config.display());
            println!("Dink URL:   {}/v1/dink/{}", base, raw_token);
            println!(
                "Note:       Restart e4d-render to load the new route. Save the Dink URL above now."
            );
        }
        Commands::Check { config, cache_dir } => {
            let mut cfg = ServiceConfig::load(&config)?;
            if let Some(dir) = cache_dir {
                cfg.cache_dir = dir.to_string_lossy().to_string();
            }
            cfg.ffmpeg_bin = discover_ffmpeg_binary(&cfg.ffmpeg_bin);
            let ffmpeg_ver = check_ffmpeg_available(&cfg.ffmpeg_bin)
                .with_context(|| format!("FFmpeg not found. {}", ffmpeg_install_hint()))?;
            check_cache_dir_writable(std::path::Path::new(&cfg.cache_dir))?;
            println!(
                "Configuration valid: {} route(s), listen={}, default={}x{}@{}fps ({:?}), concurrency={}, threads={}, low_priority={}.",
                cfg.routes.len(),
                cfg.listen,
                cfg.defaults.width,
                cfg.defaults.height,
                cfg.defaults.fps,
                cfg.defaults.trim_mode,
                cfg.worker.concurrency,
                cfg.worker.render_threads,
                cfg.worker.low_priority,
            );
            println!("FFmpeg OK:  {}", ffmpeg_ver);
            println!("Cache dir:  {} (writable)", cfg.cache_dir);
            if let Some(ref wdir) = cfg.local_watch.dir {
                println!(
                    "Watch dir:  {} (wait={}s, clips_only={})",
                    wdir, cfg.local_watch.wait_secs, cfg.local_watch.clips_only
                );
            }
        }
        Commands::Serve {
            config,
            listen,
            cache_dir,
            watch_dir,
            json_logs,
        } => {
            init_tracing(json_logs);
            let mut cfg = ServiceConfig::load(&config)?;
            if let Some(l) = listen {
                cfg.listen = l;
            }
            if let Some(c) = cache_dir {
                cfg.cache_dir = c;
            }
            if let Some(w) = watch_dir {
                cfg.local_watch.dir = if w.trim().is_empty() { None } else { Some(w) };
            }
            cfg.ffmpeg_bin = discover_ffmpeg_binary(&cfg.ffmpeg_bin);
            check_ffmpeg_available(&cfg.ffmpeg_bin)
                .with_context(|| format!("FFmpeg not found. {}", ffmpeg_install_hint()))?;
            check_cache_dir_writable(std::path::Path::new(&cfg.cache_dir))?;

            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .context("building Tokio runtime")?;
            rt.block_on(e4d_render::server::run_server(cfg))?;
        }
        Commands::Quickstart {
            config,
            discord_webhook,
            port,
            watch_dir,
            no_watch,
            watch_wait_secs,
            ffmpeg,
            threads,
            reset_token,
            setup_only,
            no_autostart,
            no_autoupdate,
            use_graphics_settings,
            no_graphics_settings,
            background,
            allow_insecure_upstream,
        } => {
            run_quickstart(QuickstartArgs {
                config,
                discord_webhook,
                port,
                watch_dir,
                no_watch,
                watch_wait_secs,
                ffmpeg,
                threads,
                reset_token,
                setup_only,
                no_autostart,
                no_autoupdate,
                use_graphics_settings,
                no_graphics_settings,
                background,
                allow_insecure_upstream,
            })?;
        }
        Commands::Autostart { action, config } => {
            run_autostart_cmd(action, config)?;
        }
        Commands::Update { check } => {
            run_update_cmd(check)?;
        }
    }
    Ok(())
}

fn run_update_cmd(check_only: bool) -> Result<()> {
    let current = env!("CARGO_PKG_VERSION");
    if check_only {
        match check_latest_release(current)? {
            Some(upd) => {
                println!(
                    "Update available: v{} -> {} ({})",
                    current, upd.tag, upd.html_url
                );
            }
            None => {
                println!("e4d-render v{} is already up to date.", current);
            }
        }
        return Ok(());
    }

    match check_and_apply_update()? {
        UpdateOutcome::UpToDate { current } => {
            println!("e4d-render v{} is already up to date.", current);
        }
        UpdateOutcome::AvailableReadOnly {
            current,
            latest,
            url,
        } => {
            println!(
                "Update available: v{} -> {}, but the install directory is read-only.",
                current, latest
            );
            println!("Download manually from: {}", url);
        }
        UpdateOutcome::Installed { from, to, exe_path } => {
            println!(
                "Updated e4d-render v{} -> {} at {}.",
                from,
                to,
                exe_path.display()
            );
            println!("Restart e4d-render if it is currently running in the background.");
        }
    }
    Ok(())
}

#[derive(Default)]
struct QuickstartArgs {
    config: Option<PathBuf>,
    discord_webhook: Option<String>,
    port: Option<u16>,
    watch_dir: Option<PathBuf>,
    no_watch: bool,
    watch_wait_secs: Option<u64>,
    ffmpeg: Option<String>,
    threads: Option<usize>,
    reset_token: bool,
    setup_only: bool,
    no_autostart: bool,
    no_autoupdate: bool,
    use_graphics_settings: bool,
    no_graphics_settings: bool,
    background: bool,
    allow_insecure_upstream: bool,
}

fn run_autostart_cmd(action: CliAutostartAction, config_opt: Option<PathBuf>) -> Result<()> {
    let config_path = config_opt
        .clone()
        .unwrap_or_else(|| default_desktop_data_dir().join("config.json"));
    match action {
        CliAutostartAction::Enable => {
            let exe = std::env::current_exe().context("resolving e4d-render executable path")?;
            let st = enable_autostart(&exe, config_opt.as_deref())?;
            if config_path.exists() {
                if let Ok(mut cfg) = ServiceConfig::load(&config_path) {
                    if cfg.autostart != Some(true) {
                        cfg.autostart = Some(true);
                        write_private_config(&config_path, &cfg, true)?;
                    }
                }
            }
            println!("Login autostart enabled.");
            println!("  Location: {}", st.location);
            if let Some(target) = st.target {
                println!("  Command:  {}", target);
            }
        }
        CliAutostartAction::Disable => {
            disable_autostart()?;
            if config_path.exists() {
                if let Ok(mut cfg) = ServiceConfig::load(&config_path) {
                    if cfg.autostart != Some(false) {
                        cfg.autostart = Some(false);
                        write_private_config(&config_path, &cfg, true)?;
                    }
                }
            }
            println!("Login autostart disabled (opted out).");
        }
        CliAutostartAction::Status => {
            let st = autostart_status()?;
            let cfg_pref = if config_path.exists() {
                ServiceConfig::load(&config_path)
                    .ok()
                    .and_then(|c| c.autostart)
            } else {
                None
            };
            println!(
                "Autostart: {}",
                if st.enabled { "enabled" } else { "disabled" }
            );
            println!("Location:  {}", st.location);
            if let Some(target) = st.target {
                println!("Target:    {}", target);
            }
            println!(
                "Config:    {}",
                match cfg_pref {
                    Some(true) => "opted in (auto-updates path on launch)",
                    Some(false) => "opted out",
                    None => "unset",
                }
            );
        }
    }
    Ok(())
}

fn run_quickstart(args: QuickstartArgs) -> Result<()> {
    let explicit_config = args.config.clone();
    let config_path = args
        .config
        .unwrap_or_else(|| default_desktop_data_dir().join("config.json"));
    if args.background && !config_path.exists() {
        bail!(
            "no configuration found at {}; run e4d-render interactively once to set up your Discord webhook",
            config_path.display()
        );
    }
    if args.background && !args.setup_only {
        detach_background_console_if_needed();
    }
    let data_dir = config_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(default_desktop_data_dir);
    let url_file = data_dir.join("dink-url.txt");
    let log_file = data_dir.join("e4d-render.log");

    let env_webhook = std::env::var("E4D_DISCORD_WEBHOOK")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let supplied_webhook = args
        .discord_webhook
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or(env_webhook);

    let existed_before = config_path.exists();
    let (mut cfg, mut dink_url) = if existed_before {
        let mut cfg = ServiceConfig::load(&config_path)?;
        let mut dirty = false;

        if let Some(p) = args.port {
            cfg.listen = format!("127.0.0.1:{}", p);
            dirty = true;
        }
        if let Some(ref f) = args.ffmpeg {
            cfg.ffmpeg_bin = f.clone();
            dirty = true;
        }
        if let Some(t) = args.threads {
            cfg.worker.render_threads = t.clamp(1, 16);
            dirty = true;
        }
        if args.no_watch {
            if cfg.local_watch.dir.is_some() {
                cfg.local_watch.dir = None;
                dirty = true;
            }
        } else if let Some(ref wdir) = args.watch_dir {
            cfg.local_watch.dir = Some(wdir.to_string_lossy().to_string());
            dirty = true;
        }
        if let Some(wsecs) = args.watch_wait_secs {
            cfg.local_watch.wait_secs = wsecs.min(60);
            dirty = true;
        }
        if args.allow_insecure_upstream && !cfg.allow_insecure_upstream {
            cfg.allow_insecure_upstream = true;
            dirty = true;
        }
        if args.no_autostart && cfg.autostart != Some(false) {
            cfg.autostart = Some(false);
            dirty = true;
        } else if !args.setup_only && cfg.autostart.is_none() {
            let want = if args.background {
                true
            } else if io::stdin().is_terminal() {
                prompt_for_autostart()?
            } else {
                true
            };
            cfg.autostart = Some(want);
            dirty = true;
        }
        if args.no_autoupdate && cfg.auto_update != Some(false) {
            cfg.auto_update = Some(false);
            dirty = true;
        }
        if args.use_graphics_settings && cfg.graphics.enabled != Some(true) {
            cfg.graphics.enabled = Some(true);
            dirty = true;
        } else if args.no_graphics_settings && cfg.graphics.enabled != Some(false) {
            cfg.graphics.enabled = Some(false);
            dirty = true;
        } else if !args.setup_only && !args.background && cfg.graphics.enabled.is_none() && io::stdin().is_terminal() {
            let detected = describe_detected_runelite_graphics(&cfg.graphics);
            let want = prompt_for_graphics_settings(&detected)?;
            cfg.graphics.enabled = Some(want);
            dirty = true;
        }
        if let Some(wh) = supplied_webhook {
            validate_discord_webhook_url(&wh, cfg.allow_insecure_upstream)?;
            if let Some(route) = cfg.routes.first_mut() {
                route.discord_webhook_url = wh;
                dirty = true;
            }
        }

        let dink_url = if args.reset_token {
            let raw_token = generate_route_token();
            let hash = hash_token_hex(&raw_token);
            if let Some(route) = cfg.routes.first_mut() {
                route.token_sha256 = hash;
                dirty = true;
            }
            let url = format!("http://{}/v1/dink/{}", cfg.listen, raw_token);
            write_private_text_file(&url_file, &format!("{}\n", url))?;
            Some(url)
        } else {
            let saved = std::fs::read_to_string(&url_file)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            // Keep displayed port in sync if user changed --port on an existing config.
            saved.map(|u| {
                if let Some((_, tok)) = u.rsplit_once("/v1/dink/") {
                    let updated = format!("http://{}/v1/dink/{}", cfg.listen, tok);
                    if updated != u {
                        let _ = write_private_text_file(&url_file, &format!("{}\n", updated));
                    }
                    updated
                } else {
                    u
                }
            })
        };

        if dirty {
            write_private_config(&config_path, &cfg, true)?;
        }
        (cfg, dink_url)
    } else {
        if args.background {
            bail!(
                "no configuration found at {}; run e4d-render interactively once to set up your Discord webhook",
                config_path.display()
            );
        }
        println!("First-time setup for local e4d-render (no external server required).");
        let webhook = match supplied_webhook {
            Some(wh) => {
                validate_discord_webhook_url(&wh, args.allow_insecure_upstream)?;
                wh
            }
            None => prompt_for_discord_webhook(args.allow_insecure_upstream)?,
        };
        let autostart_pref = if args.no_autostart {
            Some(false)
        } else if args.setup_only {
            None
        } else if io::stdin().is_terminal() {
            Some(prompt_for_autostart()?)
        } else {
            Some(true)
        };
        let graphics_pref = if args.use_graphics_settings {
            Some(true)
        } else if args.no_graphics_settings {
            Some(false)
        } else if args.setup_only {
            None
        } else if io::stdin().is_terminal() {
            let detected = describe_detected_runelite_graphics(&GraphicsConfig::default());
            Some(prompt_for_graphics_settings(&detected)?)
        } else {
            Some(false)
        };

        let raw_token = generate_route_token();
        let token_sha256 = hash_token_hex(&raw_token);
        let listen = format!("127.0.0.1:{}", args.port.unwrap_or(8092));
        let default_watch = if args.no_watch {
            None
        } else {
            args.watch_dir
                .or_else(default_runelite_clips_dir)
                .map(|p| p.to_string_lossy().to_string())
        };

        let mut cfg = ServiceConfig {
            listen: listen.clone(),
            cache_dir: data_dir.join("cache").to_string_lossy().to_string(),
            cache_max_bytes: 1024 * 1024 * 1024, // 1 GiB desktop disk cache cap
            ffmpeg_bin: args.ffmpeg.unwrap_or_else(|| "ffmpeg".into()),
            local_watch: LocalWatchConfig {
                dir: default_watch,
                wait_secs: args.watch_wait_secs.unwrap_or(10).min(60),
                lookback_secs: 12,
                clips_only: true,
            },
            autostart: autostart_pref,
            auto_update: if args.no_autoupdate {
                Some(false)
            } else {
                Some(true)
            },
            graphics: GraphicsConfig {
                enabled: graphics_pref,
                ..GraphicsConfig::default()
            },
            allow_insecure_upstream: args.allow_insecure_upstream,
            routes: vec![RouteConfig {
                id: "local-runelite".into(),
                token_sha256,
                discord_webhook_url: webhook,
                render: None,
            }],
            ..ServiceConfig::default()
        };
        cfg.worker.concurrency = 1;
        cfg.worker.max_queue = 8;
        cfg.worker.render_threads = args.threads.unwrap_or(2).clamp(1, 16);
        cfg.worker.low_priority = true;
        cfg.worker.trim_heavy_caches_after_job = true;

        write_private_config(&config_path, &cfg, false)?;
        let url = format!("http://{}/v1/dink/{}", listen, raw_token);
        write_private_text_file(&url_file, &format!("{}\n", url))?;
        (cfg, Some(url))
    };

    // Sync OS login autostart registration unless running `--setup-only`.
    let mut autostart_banner = match cfg.autostart {
        Some(true) => "enabled".to_string(),
        Some(false) => "disabled (opted out; run `e4d-render autostart enable` to turn on)".to_string(),
        None => "not configured".to_string(),
    };
    if !args.setup_only {
        if args.no_autostart {
            let _ = disable_autostart();
        } else if cfg.autostart == Some(true) {
            if let Ok(exe) = std::env::current_exe() {
                match enable_autostart(&exe, explicit_config.as_deref()) {
                    Ok(st) => {
                        autostart_banner = format!("enabled ({})", st.location);
                    }
                    Err(err) => {
                        autostart_banner = format!("failed to register ({})", err);
                    }
                }
            }
        }
    }

    cfg.ffmpeg_bin = discover_ffmpeg_binary(&cfg.ffmpeg_bin);
    let ffmpeg_ver = check_ffmpeg_available(&cfg.ffmpeg_bin)
        .with_context(|| format!("FFmpeg not found. {}", ffmpeg_install_hint()))?;
    check_cache_dir_writable(Path::new(&cfg.cache_dir))?;

    // Check if an existing `e4d-render` instance is already serving on this loopback port (e.g.,
    // started silently at Windows login) BEFORE attempting any bind or port fallback.
    let existing_relay = probe_running_relay(&cfg.listen);

    // Initialize logging and run verified auto-update BEFORE binding the HTTP socket so a
    // self-update relaunch never holds the port open against the newly spawned process.
    let should_auto_update = !args.setup_only
        && existing_relay.is_none()
        && !cfg!(debug_assertions)
        && !args.no_autoupdate
        && cfg.auto_update != Some(false)
        && std::env::var_os(SKIP_UPDATE_ENV).is_none();

    if !args.setup_only && existing_relay.is_none() {
        if args.background {
            init_tracing_to_file(&log_file);
        } else {
            init_tracing(false);
        }
    }

    if should_auto_update {
        match check_and_apply_update() {
            Ok(UpdateOutcome::Installed { from, to, exe_path }) => {
                tracing::info!(
                    from = %from,
                    to = %to,
                    exe = %exe_path.display(),
                    "installed verified update; restarting into new release"
                );
                if !args.background {
                    println!("Updated e4d-render v{} -> {}; restarting...", from, to);
                }
                if let Err(err) = relaunch_updated_binary(&exe_path, args.background) {
                    tracing::warn!(error = %err, "failed to relaunch updated binary; continuing with current version");
                }
            }
            Ok(UpdateOutcome::AvailableReadOnly {
                current,
                latest,
                url,
            }) => {
                tracing::info!(
                    current = %current,
                    latest = %latest,
                    url = %url,
                    "newer release available (install folder is read-only)"
                );
            }
            Ok(UpdateOutcome::UpToDate { .. }) => {}
            Err(err) => {
                tracing::warn!(error = %err, "auto-update check failed; continuing startup");
            }
        }
    }

    // Bind (or probe, for `--setup-only`) the HTTP listener BEFORE printing the Dink URL so that
    // if the configured port (e.g. 8092) is blocked by a Windows Hyper-V/WSL2/Docker excluded port
    // reservation (os error 10013) or another app (os error 10048), we automatically pick a working
    // port, persist it to config.json + dink-url.txt, and show the real working URL.
    let mut port_fallback_notice: Option<(std::net::SocketAddr, std::net::SocketAddr, String)> =
        None;
    let bound_listener: Option<std::net::TcpListener> = if existing_relay.is_none() {
        let desired_addr: std::net::SocketAddr = cfg
            .listen
            .parse()
            .with_context(|| format!("parsing listen address '{}'", cfg.listen))?;
        let (listener, actual_addr, first_err) =
            e4d_render::server::bind_listener_with_fallback(desired_addr)?;
        if actual_addr != desired_addr {
            cfg.listen = actual_addr.to_string();
            write_private_config(&config_path, &cfg, true)?;
            if let Some(ref cur_url) = dink_url {
                if let Some((_, tok)) = cur_url.rsplit_once("/v1/dink/") {
                    let updated = format!("http://{}/v1/dink/{}", cfg.listen, tok);
                    let _ = write_private_text_file(&url_file, &format!("{}\n", updated));
                    dink_url = Some(updated);
                }
            }
            let reason = first_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "ephemeral port requested".to_string());
            if !args.setup_only {
                tracing::warn!(
                    requested = %desired_addr,
                    selected = %actual_addr,
                    reason = %reason,
                    "preferred listen port unavailable; switched to fallback port and updated config.json"
                );
            }
            port_fallback_notice = Some((desired_addr, actual_addr, reason));
        }
        if args.setup_only {
            drop(listener);
            None
        } else {
            Some(listener)
        }
    } else {
        None
    };

    if !args.background {
        println!("============================================================");
        println!("  e4d-render — Local RuneLite / Dink Webhook Relay");
        println!("============================================================");
        println!("  Config:     {}", config_path.display());
        println!("  Cache dir:  {}", cfg.cache_dir);
        println!("  FFmpeg:     {} ({})", cfg.ffmpeg_bin, ffmpeg_ver);
        println!("  Autostart:  {}", autostart_banner);
        println!(
            "  Updates:    {}",
            if args.no_autoupdate || cfg.auto_update == Some(false) {
                "disabled (--no-autoupdate)"
            } else {
                "auto-update on restart (verified signed releases)"
            }
        );
        println!(
            "  Graphics:   {}",
            if cfg.graphics.is_active() {
                describe_detected_runelite_graphics(&cfg.graphics)
            } else {
                "classic OSRS (pass --use-graphics-settings to use RuneLite GPU/117 HD)".to_string()
            }
        );
        println!(
            "  Safety:     {} | {} render threads | idle RAM cache trim={}",
            if cfg.worker.low_priority {
                "low CPU priority"
            } else {
                "normal CPU priority"
            },
            cfg.worker.render_threads,
            cfg.worker.trim_heavy_caches_after_job
        );
        match cfg.local_watch.dir.as_deref() {
            Some(dir) => {
                let status = if Path::new(dir).is_dir() {
                    "active"
                } else {
                    "waiting for 3d-recorder to create folder"
                };
                println!(
                    "  Clip watch: {} ({}, wait={}s)",
                    dir, status, cfg.local_watch.wait_secs
                );
            }
            None => {
                println!("  Clip watch: disabled (only direct .e4d uploads will render)");
            }
        }
        println!(
            "  3D replay:  embertide_link={} (reads clip-links.json)",
            cfg.defaults.include_embertide_link
        );
        if let Some((orig, actual, ref reason)) = port_fallback_notice {
            println!();
            println!(
                "  NOTE: Port {} was unavailable ({}).",
                orig.port(),
                reason
            );
            println!(
                "        Automatically switched to {} and saved it to config.json.",
                actual
            );
            if existed_before {
                println!(
                    "        Update RuneLite -> Dink -> Primary Webhook URLs to the new URL below."
                );
            }
        }
        println!();
        if let Some(ref url) = dink_url {
            println!("  Paste this URL into RuneLite -> Dink -> Primary Webhook URLs:");
            println!();
            println!("    {}", url);
            println!();
            println!("  Tips:");
            println!("    - Enable 'Share every clip' in RuneLite's 3D Recorder plugin for");
            println!("      1-click 'Watch in 3D on Embertide' links inside every Discord embed.");
            println!("    - Append ?watch=0 on Dink overrides (Bank Value / Metadata) for");
            println!("      instant forwarding without waiting for a 3D clip.");
        } else {
            println!(
                "  Dink URL not found in {}. Run with --reset-token to generate a new URL.",
                url_file.display()
            );
        }
        println!("============================================================");
    }

    if args.setup_only {
        return Ok(());
    }

    if let Some(running_ver) = existing_relay {
        if !args.background {
            println!();
            println!(
                "  e4d-render v{} is already running in the background on http://{}.",
                running_ver, cfg.listen
            );
            println!("  Background log: {}", log_file.display());
            println!("  To disable login autostart: e4d-render autostart disable");
            if launched_in_own_console() {
                pause_own_console();
            }
        }
        return Ok(());
    }

    let listener = bound_listener.expect("listener bound when no existing relay is running");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("building Tokio runtime")?;
    rt.block_on(e4d_render::server::run_server_with_listener(cfg, listener))
}

fn pause_own_console() {
    let _ = write!(io::stderr(), "\nPress Enter to close...");
    let _ = io::stderr().flush();
    let mut _line = String::new();
    let _ = io::stdin().read_line(&mut _line);
}

fn probe_running_relay(listen: &str) -> Option<String> {
    let target = match listen.parse::<std::net::SocketAddr>() {
        Ok(addr) if addr.ip().is_unspecified() => {
            if addr.is_ipv6() {
                format!("[::1]:{}", addr.port())
            } else {
                format!("127.0.0.1:{}", addr.port())
            }
        }
        Ok(addr) => addr.to_string(),
        Err(_) => listen.to_string(),
    };
    let url = format!("http://{}/healthz", target);
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_millis(350))
        .timeout_read(Duration::from_millis(450))
        .build();
    let resp = agent.get(&url).call().ok()?;
    if resp.status() != 200 {
        return None;
    }
    let mut body = String::new();
    let mut limited = std::io::Read::take(resp.into_reader(), 4096);
    std::io::Read::read_to_string(&mut limited, &mut body).ok()?;
    let val: serde_json::Value = serde_json::from_str(&body).ok()?;
    if val.get("status").and_then(|v| v.as_str()) == Some("ok") {
        return Some(
            val.get("version")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string(),
        );
    }
    None
}

fn prompt_for_autostart() -> Result<bool> {
    println!();
    print!("Start e4d-render automatically in the background when you sign in? [Y/n]: ");
    io::stdout().flush()?;
    let mut line = String::new();
    let n = io::stdin().read_line(&mut line)?;
    if n == 0 {
        return Ok(true);
    }
    let trimmed = line.trim().to_ascii_lowercase();
    Ok(!matches!(trimmed.as_str(), "n" | "no" | "0" | "false"))
}

fn prompt_for_graphics_settings(detected: &str) -> Result<bool> {
    println!();
    println!("  Detected RuneLite graphics: {}", detected);
    println!("  Note: Applying GPU / 117 HD lighting, sky, and seasonal effects may use more CPU per clip.");
    print!("Would you like to use your GPU/117 HD settings? [y/N]: ");
    io::stdout().flush()?;
    let mut line = String::new();
    let n = io::stdin().read_line(&mut line)?;
    if n == 0 {
        return Ok(false);
    }
    let trimmed = line.trim().to_ascii_lowercase();
    Ok(matches!(trimmed.as_str(), "y" | "yes" | "1" | "true"))
}

fn prompt_for_discord_webhook(allow_insecure_upstream: bool) -> Result<String> {
    println!();
    println!("Enter your Discord webhook URL (e.g. https://discord.com/api/webhooks/ID/TOKEN):");
    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        print!("> ");
        io::stdout().flush()?;
        line.clear();
        let n = stdin.read_line(&mut line)?;
        if n == 0 {
            bail!(
                "no Discord webhook URL provided on stdin; pass --discord-webhook <url> or set E4D_DISCORD_WEBHOOK"
            );
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match validate_discord_webhook_url(trimmed, allow_insecure_upstream) {
            Ok(()) => return Ok(trimmed.to_string()),
            Err(err) => {
                println!("Invalid Discord webhook URL: {}", err);
                println!("Expected format: https://discord.com/api/webhooks/<id>/<token>");
            }
        }
    }
}

fn init_tracing(json_logs: bool) {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    if json_logs {
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .json()
            .init();
    } else {
        tracing_subscriber::fmt().with_env_filter(filter).init();
    }
}

fn init_tracing_to_file(log_path: &Path) {
    const MAX_LOG_BYTES: u64 = 5 * 1024 * 1024;
    if let Some(parent) = log_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if std::fs::metadata(log_path).map(|m| m.len()).unwrap_or(0) > MAX_LOG_BYTES {
        let _ = std::fs::write(log_path, b"");
    }
    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
    {
        Ok(file) => {
            let filter = tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
            tracing_subscriber::fmt()
                .with_env_filter(filter)
                .with_ansi(false)
                .with_writer(std::sync::Mutex::new(file))
                .init();
        }
        Err(_) => init_tracing(false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_invocation_defaults_to_quickstart() {
        let cli = Cli::try_parse_from(["e4d-render"]).expect("zero-arg CLI should parse");
        assert!(cli.cmd.is_none());
    }

    #[test]
    fn explicit_subcommands_still_parse() {
        let cli = Cli::try_parse_from(["e4d-render", "quickstart", "--setup-only", "--no-autostart"])
            .expect("quickstart subcommand should parse");
        assert!(matches!(
            cli.cmd,
            Some(Commands::Quickstart {
                setup_only: true,
                no_autostart: true,
                ..
            })
        ));
        let cli2 = Cli::try_parse_from(["e4d-render", "autostart", "status"])
            .expect("autostart subcommand should parse");
        assert!(matches!(
            cli2.cmd,
            Some(Commands::Autostart {
                action: CliAutostartAction::Status,
                ..
            })
        ));
        let cli3 = Cli::try_parse_from(["e4d-render", "update", "--check"])
            .expect("update subcommand should parse");
        assert!(matches!(
            cli3.cmd,
            Some(Commands::Update { check: true })
        ));
    }
}
