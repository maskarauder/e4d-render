# e4d-render

Standalone headless Old School RuneScape `.e4d` ([3D Replay Recorder](https://github.com/Zoinkwiz/3d-recorder) / Embertide) renderer to H.264/AAC MP4 and local **Dink → Discord** webhook relay, written in pure Rust + FFmpeg (no browser, no X11, no GPU, and no external server required).

When RuneLite's **Dink** plugin fires a notification (level up, death, loot drop, combat achievement, etc.) and **3D Replay Recorder** saves a clip, `e4d-render` automatically pairs the two on your computer, renders the 3D replay with authentic OSRS visuals, HUD, and audio into an inline-playable Discord MP4 (using Dink's screenshot as the poster thumbnail), and optionally links straight to the interactive 3D replay on Embertide.

---

## Quickstart (Local Desktop — Windows, macOS & Linux)

You can run `e4d-render` right alongside RuneLite on the same computer with no VPS, domain, or Docker needed.

### 1. Prerequisites

- **FFmpeg** (only runtime dependency):
  - **Windows:** `winget install Gyan.FFmpeg` (or place `ffmpeg.exe` next to `e4d-render.exe`)
  - **macOS:** `brew install ffmpeg` (or place `ffmpeg` next to `e4d-render`)
  - **Linux (Ubuntu/Debian):** `sudo apt-get update && sudo apt-get install --yes ffmpeg`
- **RuneLite plugins:**
  - **Dink** (Plugin Hub)
  - **3D Replay Recorder** (Plugin Hub)

### 2. Download a Release (or Build from Source)

**Option A — Prebuilt binary (recommended):**
Download the archive for your OS from the [GitHub Releases](https://github.com/maskarauder/e4d-render/releases) page and extract it.

**Option B — Build from source** (requires [Rust](https://rustup.rs/)):

```sh
git clone https://github.com/maskarauder/e4d-render.git
cd e4d-render
cargo build --release --locked
```

The compiled binary is written to `target/release/e4d-render` (`target\release\e4d-render.exe` on Windows).

### 3. Launch `quickstart`

- **Windows:** Double-click `e4d-render.exe` directly (launching with no arguments defaults to `quickstart`; [`scripts/start-windows.bat`](scripts/start-windows.bat) is also provided for source builds)
- **macOS:** Double-click `start-macos.command` (or run `./e4d-render` in Terminal)
- **Linux:** Run `./e4d-render` (or `./e4d-render quickstart`)

On first launch, `quickstart` will:
1. Ask for your Discord channel webhook URL (saved privately in `%APPDATA%\e4d-render\config.json` on Windows, `~/Library/Application Support/e4d-render/config.json` on macOS, or `~/.config/e4d-render/config.json` on Linux).
2. Ask whether to **auto-start silently in the background when you sign in** (defaults to **Yes**; press `n` or pass `--no-autostart` to opt out).
   - **Windows:** Registers a per-user Startup App (`HKCU\...\Run\e4d-render` — also toggleable in **Settings → Apps → Startup**) and hides its console window at login, logging to `%APPDATA%\e4d-render\e4d-render.log`.
   - **macOS:** Installs a per-user LaunchAgent in `~/Library/LaunchAgents/`.
   - **Linux:** Installs a `systemd --user` service (or XDG `~/.config/autostart/e4d-render.desktop`).
   - Toggle anytime with `e4d-render autostart enable`, `e4d-render autostart disable`, or `e4d-render autostart status`.
3. Enable **Desktop Safety Mode** so rendering never interferes with RuneLite:
   - Low OS process priority (`BELOW_NORMAL_PRIORITY_CLASS` + hidden FFmpeg console on Windows; `nice +15` on macOS/Linux) and `2` render threads (`0%` GPU usage).
   - Post-job heavy RAM cache trimming (~80 MiB idle RAM even when left running all day) with a 1 GiB disk cache cap.
   - Bounded job queue (`8`) with automatic PNG fallback if a render ever fails or times out.
4. Auto-watch `~/.runelite/plugin-data/3d-recorder` for newly saved `-clip-*.e4d` files and pair them with incoming Dink notifications.
5. Print a ready-to-paste local webhook URL:
   ```text
   http://127.0.0.1:8092/v1/dink/<your-route-token>
   ```
   (Also saved to `dink-url.txt` alongside your config file.)

### 4. Configure RuneLite

1. **Dink → Primary Webhook URLs:** Paste your `http://127.0.0.1:8092/v1/dink/<your-route-token>` URL.
   - *Tip:* For Dink event types that never save a 3D clip (e.g., Bank Value or Metadata overrides), append `?watch=0` so they forward to Discord immediately without waiting for the clip flush window.
2. **3D Replay Recorder:** Enable your desired **Auto-clip** triggers (Level Up, Death, Loot, etc.).
   - *3D Replay links on Embertide:* Enable **"Share every clip"** in `3D Replay Recorder`. When enabled, `e4d-render` reads `clip-links.json` (never exposing `owner_key`) and adds a 1-click **Watch in 3D on Embertide** link straight into the Discord embed alongside the MP4.

That's it — trigger any Dink event in-game and your Discord channel will receive the rich Dink embed with an inline playable MP4!

---

## Per-Webhook Query Parameters

Append optional query parameters to any Dink webhook URL to customize behavior per channel or override:

| Parameter | Values | Effect |
| --- | --- | --- |
| `watch` | `0` / `1` | Disable (`0`) waiting for a local `.e4d` clip (instant passthrough) |
| `res` | `fixed-raw`, `fixed`, `540p`, `720p` | Output resolution preset (`512×334`, `768×504`, `960×540`, `1280×720`) |
| `camera` | `recorded`, `follow`, `orbit`, `isometric` | Camera mode (default `recorded`) |
| `thumbnail` | `0` / `1` | Prepend Dink's screenshot as Frame 0 poster thumbnail (default `1`) |
| `embertide_link` | `0` / `1` | Inject 1-click Embertide 3D link from `clip-links.json` (default `1`) |

---

## Features

- **Full `.e4d` format support (`src/e4d.rs`):** Reads both raw binary `E4D v1` containers (with `binary-v1` motion) and gzipped NDJSON (`mccr/0.1`, `e4d.spatial/1`, `e4d.osrs/7`) with strict decompression limits (gzip-bomb protection). Supports multi-scene transitions (`mccr.scene`), flat bridges and under-bridge scenery, Sailing boats (`osrs.boat` decks, hulls, facilities, `osrs.motion.boats`, and `scope: "gone"` lifetimes), other players, dynamic NPC variants, ground items, floor/actor spotanims, and pitched parabolic projectiles.
- **Authentic OSRS 3D rendering (`src/cache/`, `src/scene.rs`, `src/raster.rs`):**
  - On-demand [OpenRS2 Archive](https://archive.openrs2.org/) client that resolves each clip's `cache_revision` automatically (including after Wednesday OSRS updates).
  - Classic vertex/bone animations (`tt == 0..3`), face alpha animations (`tt == 5`, e.g., level-up fireworks), Maya skeletal animations (`Animaya`), model face-priority z-biasing, and Index 9 perspective-correct UV textures with scrolling lava/rivers/currents.
- **Live OSRS HUD & Audio (`src/hud.rs`, `src/audio.rs`):**
  - Authentic OpenRS2 prayer/PK headicons, `multihitsplats`, bitmap fonts, 3D inventory item icon projection, and edge-anchored `osrs.widgets` HUD (compass, minimap, orbs, XP drops, inventory/prayer panels, chatbox, boss HP bar, and click markers).
  - Jagex Index 4 procedural SFX synthesizer plus optional embedded 16 kHz microphone (`osrs.microphone`) or sidecar voice audio mixing.
- **Hardened Dink Webhook Relay (`src/server.rs`, `src/local_watch.rs`, `src/queue.rs`, `src/worker.rs`, `src/discord.rs`):**
  - Constant-time SHA-256 route-token authentication, strict Discord webhook URL allowlist (SSRF-proof, redirects disabled), private `0600` config/token permissions on Unix, and bounded concurrency/decompression/rate-limit budgets.
  - Immediate `202 Accepted` async queueing so Dink never times out, per-webhook `429 Retry-After` pacing, tail-trimmed clip duration (preserving deaths/drops at the end), and adaptive H.264/AAC encoding targeting Discord's 10 MB webhook cap.

---

## CLI Reference

```sh
# Interactive local desktop setup & relay (Windows / macOS / Linux; pass --no-autostart to opt out)
e4d-render quickstart

# Manage login autostart anytime
e4d-render autostart status
e4d-render autostart enable
e4d-render autostart disable

# Inspect metadata, duration, scenes, actors, and audio tracks in a .e4d file
e4d-render inspect clip.e4d

# Render a clip directly to MP4
e4d-render render clip.e4d -o out.mp4 --res 540p --camera recorded --thumbnail shot.png --threads 2

# Initialize a server webhook relay config (stores only SHA-256 token hashes)
e4d-render init \
  --config e4d-render-private/config.json \
  --route-id clan-main \
  --discord-webhook "https://discord.com/api/webhooks/ID/TOKEN" \
  --public-url "https://clips.example.com"

# Add another channel route to an existing config
e4d-render route-add \
  --config e4d-render-private/config.json \
  --route-id inferno-deaths \
  --discord-webhook "https://discord.com/api/webhooks/OTHER_ID/OTHER_TOKEN" \
  --public-url "https://clips.example.com"

# Validate config, FFmpeg, and cache directory
e4d-render check --config e4d-render-private/config.json

# Start the HTTP webhook relay
e4d-render serve --config e4d-render-private/config.json
```

For Linux VPS hosting behind Caddy (`deploy/e4d-render.service`, `deploy/Caddyfile.snippet`, `deploy/install.sh`) and horizontal scaling notes, see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

---

## Development & Testing

```sh
cargo test
```

Optional local end-to-end clip tests automatically run when you point `E4D_TEST_CLIP` at a local `.e4d` recording:

```sh
E4D_TEST_CLIP=/path/to/clip.e4d cargo test
```

---

## License & Third-Party Notices

Licensed under the **BSD 2-Clause License** — see [LICENSE](LICENSE).

See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) for open-source attributions (RuneLite, `Zoinkwiz/3d-recorder`, `osrscachereader`, Creator's Kit), FFmpeg subprocess usage, and the Old School RuneScape / Jagex Fan Content Policy notice.
