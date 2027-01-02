# e4d-render

[![CI](https://github.com/maskarauder/e4d-render/actions/workflows/ci.yml/badge.svg)](https://github.com/maskarauder/e4d-render/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/release/maskarauder/e4d-render)](https://github.com/maskarauder/e4d-render/releases/latest)
[![License: BSD-2-Clause](https://img.shields.io/badge/license-BSD--2--Clause-blue.svg)](LICENSE)

> **Website:** [maskarauder.com/e4d-render](https://maskarauder.com/e4d-render/) · **Setup Guide:** [OSRS Dink Video Messages Guide](https://maskarauder.com/guides/dink-video-messages-osrs/)

Turn your Old School RuneScape **Dink** Discord notifications into inline-playable **3D replay videos** automatically — right on your own PC, with no external server, browser, GPU, or Docker required.

`e4d-render` is a standalone, pure-Rust + FFmpeg headless renderer for `.e4d` replays recorded by RuneLite's **[3D Replay Recorder](https://github.com/Zoinkwiz/3d-recorder)** (Embertide) plugin. When **Dink** fires a notification (level up, death, loot drop, combat achievement, pet, etc.), `e4d-render` pairs it with the newly saved `.e4d` clip, renders authentic OSRS 3D visuals, HUD, and audio into an H.264/AAC MP4 (using Dink's screenshot as the poster thumbnail), and posts it straight to your Discord webhook — optionally with a 1-click **Watch in 3D on Embertide** link.

---

## How It Works

```text
RuneLite (Dink + 3D Replay Recorder)
   │  POST http://127.0.0.1:8092/v1/dink/<token>
   ▼
e4d-render (runs quietly on your PC, 0% GPU, low CPU priority)
   ├── Auto-pairs Dink event with ~/.runelite/plugin-data/3d-recorder/*-clip-*.e4d
   ├── Fetches missing OSRS models/sprites/sounds on demand from OpenRS2
   ├── Renders 3D scene + OSRS HUD + audio → H.264/AAC MP4 (<10 MB for Discord)
   ├── Prepends Dink's screenshot as Frame 0 (Discord video poster thumbnail)
   └── Reads public Embertide share URL from clip-links.json (never exposes owner_key)
   │
   ▼
Discord Channel Webhook (rich Dink embed + playable MP4 + optional 3D link)
```

*(If no `.e4d` clip is saved for an event — or if rendering ever fails — `e4d-render` automatically forwards Dink's original screenshot so you never miss a notification.)*

---

## Quickstart (Windows, macOS & Linux)

Prefer a walkthrough with screenshots? See the **[OSRS Dink Video Messages Guide](https://maskarauder.com/guides/dink-video-messages-osrs/)** or the **[e4d-render overview page](https://maskarauder.com/e4d-render/)**.

### 1. Prerequisites

- **FFmpeg** (only runtime dependency):
  - **Windows:** `winget install Gyan.FFmpeg` *(restart your terminal/Explorer after installing, or drop `ffmpeg.exe` next to `e4d-render.exe`)*
  - **macOS:** `brew install ffmpeg` *(or drop `ffmpeg` next to `e4d-render`)*
  - **Linux (Ubuntu/Debian):** `sudo apt-get update && sudo apt-get install --yes ffmpeg`
- **RuneLite Plugin Hub plugins:**
  - **Dink**
  - **3D Replay Recorder**

### 2. Download the Latest Release

Download the archive for your OS from the **[Releases](https://github.com/maskarauder/e4d-render/releases/latest)** page and extract it anywhere convenient (for example `C:\Tools\e4d-render` on Windows):

- **Windows (`x86_64`):** `e4d-render-v*-windows-x86_64.zip` — Authenticode-signed via Azure Trusted Signing
- **macOS (Apple Silicon):** `e4d-render-v*-macos-arm64.tar.gz`
- **macOS (Intel):** `e4d-render-v*-macos-x86_64.tar.gz`
- **Linux (`x86_64`):** `e4d-render-v*-linux-x86_64.tar.gz`

Every release includes `SHA256SUMS.txt` for verifying downloads.

<details>
<summary>Or build from source (requires Rust)</summary>

```sh
git clone https://github.com/maskarauder/e4d-render.git
cd e4d-render
cargo build --release --locked
```

The compiled binary is written to `target/release/e4d-render` (`target\release\e4d-render.exe` on Windows).

</details>

### 3. First-Time Setup

- **Windows:** Double-click **`e4d-render.exe`** directly *(launching with no arguments defaults to `quickstart`)*.
- **macOS:** Double-click **`start-macos.command`** *(if Gatekeeper prompts on an unsigned macOS binary, right-click → Open, or run `xattr -dr com.apple.quarantine .` in the extracted folder)*.
- **Linux:** Run `./e4d-render`.

On first launch, `quickstart` walks you through three quick prompts:
1. **Your Discord webhook URL** — saved privately in `%APPDATA%\e4d-render\config.json` (Windows), `~/Library/Application Support/e4d-render/config.json` (macOS), or `~/.config/e4d-render/config.json` (Linux, mode `0600`).
2. **Start automatically in the background when you sign in? `[Y/n]`** — defaults to **Yes** (press `n` or pass `--no-autostart` to opt out):
   - **Windows:** Adds a per-user Startup App (`HKCU\...\Run\e4d-render`, also toggleable in **Windows Settings → Apps → Startup**) that runs silently with no console window and logs to `%APPDATA%\e4d-render\e4d-render.log`.
   - **macOS:** Installs a per-user LaunchAgent in `~/Library/LaunchAgents/`.
   - **Linux:** Installs a `systemd --user` service (or XDG `~/.config/autostart/e4d-render.desktop`).
   - Change anytime with `e4d-render autostart enable`, `e4d-render autostart disable`, or `e4d-render autostart status`.
3. **Would you like to use your GPU/117 HD settings? `[y/N]`** — defaults to **No** (classic OSRS software look; opt in with `y` or `--use-graphics-settings`, or opt out with `--no-graphics-settings`). When enabled, `e4d-render` reads your active RuneLite profile's GPU / 117 HD visual settings (draw distance, smooth distance & ground fog, per-area atmospheric lighting, day/night cycle with sun/moon/stars, seasonal Winter snow & Autumn foliage, and color grading) — note this may use slightly more CPU per clip while still using **0% GPU**.

It then prints your local Dink webhook URL (also saved in `dink-url.txt` next to `config.json`):

```text
http://127.0.0.1:8092/v1/dink/<your-route-token>
```

> **Tip:** Once running in the background after a reboot, double-clicking `e4d-render.exe` again won't error — it detects the active background instance and shows your Dink URL, log file path, and autostart status. If port `8092` is already in use or blocked by a Windows Hyper-V / WSL2 / Docker port reservation (`os error 10013`), `quickstart` automatically picks a free port (such as `18092` or an OS-assigned port), saves it to `config.json` and `dink-url.txt`, and prints the working URL to paste into Dink.

### 4. Configure RuneLite

1. **Dink → Primary Webhook URLs:** Paste your `http://127.0.0.1:8092/v1/dink/<your-route-token>` URL.
   - *Tip:* For Dink event types that never save a 3D clip (e.g., Bank Value or Metadata overrides), append `?watch=0` so they forward to Discord immediately without waiting for the clip flush window.
2. **3D Replay Recorder (`0.10.0+`):** Turn on **Always clip → Clip Dink notifications** (automatically clips every supported Dink gameplay event — loot, levels, deaths, pets, quests, clues, Slayer, Combat Achievements, etc. — or enable individual Auto-clip triggers).
   - *1-click 3D Replay links on Embertide:* Enable **"Upload every clip"** (or **"Share every clip"**) in `3D Replay Recorder`. `e4d-render` reads the public share link (`https://embertide.gg/r/...`) from `clip-links.json` (stripping any private `key`/`claim` and never exposing `owner_key`) and embeds a clickable **Watch in 3D on Embertide** link alongside the MP4.
   - Custom relative recording subfolders configured in `3D Replay Recorder` (`recording-folder.txt`) are followed automatically.

Trigger any Dink event in-game and your Discord channel will receive the Dink embed with an inline playable MP4!

---

## Per-Webhook Query Parameters

Append optional query parameters to any Dink webhook URL to customize behavior per channel or Dink override:

| Parameter | Values | Effect |
| --- | --- | --- |
| `watch` | `0` / `1` | Disable (`0`) waiting for a local `.e4d` clip (instant passthrough) |
| `res` | `fixed-raw`, `fixed`, `540p`, `720p` | Output resolution preset (`512×334`, `768×504`, `960×540`, `1280×720`) |
| `camera` | `recorded`, `follow`, `orbit`, `isometric` | Camera mode (default `recorded`) |
| `thumbnail` | `0` / `1` | Prepend Dink's screenshot as Frame 0 poster thumbnail (default `1`) |
| `embertide_link` | `0` / `1` | Inject 1-click Embertide 3D link from `clip-links.json` (default `1`) |
| `hud` | `0` / `1` | Show/hide OSRS HUD widgets (default `1`) |
| `audio` | `0` / `1` | Enable/disable synthesized OSRS game SFX (default `1`) |
| `voice` | `0` / `1` | Include/exclude legacy `osrs.microphone` tracks in older clips (default `1`) |

---

## Features

- **Auto-Updates on Restart (verified signed releases):**
  - On startup/restart, `e4d-render` checks GitHub Releases for a newer stable release, verifies the archive's SHA-256 against `SHA256SUMS.txt`, and on Windows strictly verifies the Authenticode signature (`WinVerifyTrust` + publisher pin) before atomically replacing and relaunching itself.
  - Opt out anytime with `--no-autoupdate` (or `"auto_update": false` in `config.json`), or trigger/check manually with `e4d-render update` / `e4d-render update --check`.
- **Desktop Safety Mode (on by default):**
  - Low OS process priority (`BELOW_NORMAL_PRIORITY_CLASS` + hidden FFmpeg console on Windows; `nice +15` on macOS/Linux), `2` CPU render threads (~16–27 fps / ~9–33 s for typical 5–30 s clips), and **0% GPU usage** so RuneLite stays smooth.
  - Post-job heavy RAM cache trimming (~50 MiB steady idle RAM, ~115–180 MiB peak RAM during renders) and automatic 1 GiB disk cache pruning.
  - Bounded job queue with automatic PNG screenshot fallback if a render ever fails or times out, plus automatic loopback port fallback if port `8092` is busy or reserved by Windows Hyper-V / WSL2 / Docker.
- **Full `.e4d` format support (`src/e4d.rs`):** Reads both raw binary `E4D v1` containers (`binary-v1` motion) and gzipped NDJSON (`mccr/0.1`, `e4d.spatial/1`, `e4d.osrs/7`) with strict decompression limits. Supports multi-scene transitions (`mccr.scene`), flat bridges and under-bridge scenery, Sailing boats (`osrs.boat` decks, hulls, facilities, `osrs.motion.boats`, and `scope: "gone"` lifetimes), other players, dynamic NPC variants, ground items, floor/actor spotanims, and pitched parabolic projectiles.
- **Optional RuneLite GPU / 117 HD visual mode (`src/graphics.rs`):**
  - Reads your active RuneLite profile (`~/.runelite/profiles2/`) on demand when opted in (`--use-graphics-settings` or `"graphics": { "enabled": true }` in `config.json`).
  - Supports **GPU plugin** draw distance, smooth fog, bright textures, and `osrs.skybox` meshes, plus **117 HD** per-area atmospheric lighting (200 BSD-2-Clause environments), real-time & preset day/night cycles (sun glow, moon disk, starfield), ground fog, seasonal themes (Winter snow, Autumn meadows & varied autumn tree canopies), and saturation/contrast/color-filter grading (all on CPU with 0% GPU).
- **Authentic OSRS 3D rendering (`src/cache/`, `src/scene.rs`, `src/raster.rs`):**
  - On-demand [OpenRS2 Archive](https://archive.openrs2.org/) client that resolves each clip's `cache_revision` automatically (including after Wednesday OSRS updates).
  - Mirrors your in-game OSRS roof setting (`preferences.dat` `roofsHidden`) and RuneLite `Roof Removal` plugin settings using OSRS Index 5 map flags (`TILE_FLAG_ROOF` / `TILE_FLAG_LINK_BELOW`; override anytime via `--roofs auto|hide|selective|show`).
  - Full terrain contouring (`contoured_ground`), smooth per-vertex terrain & model normals, camera frustum culling with 8×8 spatial chunking, floor-decoration depth biasing, deterministic bridge layering, L-corner walls, classic vertex/bone & face-alpha animations, Maya skeletal animations (`Animaya`), model face-priority z-biasing, pre-filtered mipmapped bilinear Index 9 UV textures (with scrolling lava/rivers/currents), and a **3D-only FXAA pass** that smooths polygon edges while keeping HUD text and icons pixel-crisp.
- **Live OSRS HUD & Audio (`src/hud.rs`, `src/audio.rs`):**
  - Authentic OpenRS2 prayer/PK headicons, `multihitsplats`, bitmap fonts, 3D inventory item icon projection, 3D HUD widget models (`type == 6`: Quest Complete parchment scroll, wax seal, and 3D reward items), and edge-anchored `osrs.widgets` HUD (compass, orbs, smooth 30 fps XP drops, inventory/prayer panels, formatted & word-wrapped chatbox, boss HP bar, and aspect-accurate click markers).
  - **In-game 4×4 OSRS minimap:** Curved `Shaped` tiles, true `TextureDef` water colors, 1 px white walls/fences, red doors/gates, `mapscene` pixel-art trees/rocks/bushes, upright circular `WorldMapElement` map icons, and OSRS map dots (ground items, NPCs, player).
  - Jagex Index 4 procedural SFX synthesizer plus optional legacy `osrs.microphone` tracks or external `--voice` sidecar audio mixing.
- **Security & Resource Hardening (`src/server.rs`, `src/discord.rs`, `src/video.rs`):**
  - Constant-time SHA-256 route-token authentication, strict Discord webhook URL allowlist (SSRF-proof, redirects disabled), private `0600` config/token permissions on Unix, and bounded concurrency, multipart field, decompression, minimap/widget, and rate-limit budgets.
  - Immediate `202 Accepted` async queueing so Dink never times out, per-webhook `429 Retry-After` pacing, tail-trimmed clip duration (preserving deaths/drops at the end), and adaptive H.264/AAC encoding (`CRF 20` default) targeting Discord's 10 MB webhook cap.

---

## FAQ & Troubleshooting

- **Will this slow down RuneLite?**
  No. Rendering uses 0% GPU, runs at lowered OS priority with 2 CPU threads (~115–180 MiB peak RAM while rendering a clip), trims heavy decoded meshes from RAM right after each clip, and idles at ~50 MiB RAM.
- **What if port `8092` is already in use or blocked on Windows (`os error 10013`)?**
  Windows Hyper-V, WSL2, and Docker Desktop sometimes reserve port ranges covering `8092`. `e4d-render quickstart` automatically detects port conflicts (`10013` / `10048`), switches to a free fallback port (or OS-assigned port), saves it to `config.json` and `dink-url.txt`, and prints the working URL. You can also choose a specific port anytime with `e4d-render quickstart --port 18092`.
- **Where are my config, cache, and background logs stored?**
  - **Windows:** `%APPDATA%\e4d-render\` (`config.json`, `dink-url.txt`, `e4d-render.log`, `cache\`)
  - **macOS:** `~/Library/Application Support/e4d-render/` (logs: `~/Library/Logs/e4d-render.log`)
  - **Linux:** `~/.config/e4d-render/` (or `$XDG_CONFIG_HOME/e4d-render/`)
- **How do I change my Discord webhook URL later?**
  Run `e4d-render quickstart --discord-webhook "https://discord.com/api/webhooks/..."` (or edit `config.json`) and restart `e4d-render`.
- **How do I disable autostart or uninstall?**
  Run `e4d-render autostart disable` (or toggle **e4d-render** off in **Windows Settings → Apps → Startup**), stop the running process, and delete the binary plus its per-user app data folder above.

---

## CLI Reference

```sh
# Interactive local desktop setup & relay (pass --no-autostart or --no-autoupdate to opt out)
e4d-render quickstart

# Check for or install the latest signed release manually
e4d-render update --check
e4d-render update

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
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

Optional local end-to-end clip tests automatically run when you point `E4D_TEST_CLIP` at a local `.e4d` recording:

```sh
E4D_TEST_CLIP=/path/to/clip.e4d cargo test
```

---

## License & Third-Party Notices

Licensed under the **BSD 2-Clause License** — see [LICENSE](LICENSE).

See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) for open-source attributions (RuneLite, `Zoinkwiz/3d-recorder`, `osrscachereader`, Creator's Kit), FFmpeg subprocess usage, and the Old School RuneScape / Jagex Fan Content Policy notice.
