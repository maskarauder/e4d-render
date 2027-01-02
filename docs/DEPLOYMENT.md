# Deployment & Horizontal Scaling Guide

`e4d-render` runs as a single self-contained Rust binary + `ffmpeg` (no browser, no X11, no GPU required). It supports both a **single-VPS reverse-proxy deployment** (co-hosted safely alongside existing web services) and a **horizontally scalable architecture** for larger teams.

---

## Part 1: Single-VPS Deployment (Ubuntu + Caddy Reverse Proxy)

### Resource Isolation on Shared VPS (`4 vCPU / 8 GiB RAM`)
The unit file in [deploy/e4d-render.service](../deploy/e4d-render.service) applies cgroup v2 limits so rendering never degrades co-hosted services:
- `CPUQuota=200%` (max 2 of 4 vCPUs for `e4d-render` + `ffmpeg`, leaving ≥2 vCPUs free)
- `Nice=15` and `IOSchedulingClass=idle` (Caddy and other co-hosted services immediately preempt renders)
- `MemoryHigh=1G` / `MemoryMax=1536M` (safe even without swap)
- `PrivateTmp=true`, `ProtectSystem=strict`, `ReadWritePaths=/var/lib/e4d-render`

### Step 1: Download or Build the Linux Binary & Install `ffmpeg`
Install `ffmpeg` and either download `e4d-render-v*-linux-x86_64.tar.gz` from [GitHub Releases](https://github.com/maskarauder/e4d-render/releases/latest) or build from source on Ubuntu:

```bash
sudo apt-get update && sudo apt-get install --yes ffmpeg
# If building from source directly on Ubuntu:
# sudo apt-get install --yes build-essential curl
# curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
# source "$HOME/.cargo/env"
# cargo build --release --locked
```

### Step 2: Generate Private Config & Route Token
Generate `/etc/e4d-render/config.json` (or a local staging file before running `install.sh`). Only the **SHA-256 hash** of the route token is written to `config.json`; copy the printed Dink URL once:

```bash
./target/release/e4d-render init \
  --config ./e4d-render-private/config.json \
  --route-id clan-main \
  --discord-webhook "https://discord.com/api/webhooks/YOUR_ID/YOUR_TOKEN" \
  --public-url "https://clips.example.com"
```

To add more channels/clans later without touching existing routes:

```bash
sudo /usr/local/bin/e4d-render route-add \
  --config /etc/e4d-render/config.json \
  --route-id inferno-deaths \
  --discord-webhook "https://discord.com/api/webhooks/OTHER_ID/OTHER_TOKEN" \
  --public-url "https://clips.example.com"
sudo systemctl restart e4d-render
```

### Step 3: Install & Start `systemd` Service

```bash
sudo bash deploy/install.sh \
  --binary ./target/release/e4d-render \
  --config ./e4d-render-private/config.json
```

### Step 4: Expose Behind Caddy (`:443` → `127.0.0.1:8092`)
1. Add a DNS `A` record (e.g. `clips.example.com` → VPS IP).
2. Append [deploy/Caddyfile.snippet](../deploy/Caddyfile.snippet) to `/etc/caddy/Caddyfile`.
3. Validate and reload Caddy:

```bash
sudo caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile && sudo systemctl reload caddy
```

No extra UFW port or Caddy certificate ACL timer is required—Caddy terminates TLS 1.3 and proxies only `/healthz`, `/readyz`, `/v1/dink/*`, and `/v1/webhook/*` over loopback `127.0.0.1:8092`.

### Step 5: Verify

```bash
curl -fsS https://clips.example.com/healthz
curl -fsS https://clips.example.com/readyz
# Confirm unauthenticated requests are rejected (expect HTTP 401):
curl -i -X POST https://clips.example.com/v1/dink/invalid-token -H 'Content-Type: application/json' -d '{}'
```

Test with a real `.e4d` file and Dink-formatted multipart payload:

```bash
curl -i -X POST "https://clips.example.com/v1/dink/<YOUR_ROUTE_TOKEN>?camera=recorded&res=540p" \
  -F 'payload_json={"type":"DEATH","playerName":"Player","embeds":[{"title":"Death","description":"Player died in The Inferno!","image":{"url":"attachment://death.png"}}]}' \
  -F 'file=@screenshot.png;type=image/png' \
  -F 'e4d=@clip.e4d;type=application/gzip'
```

Expected behavior:
- Immediate **`202 Accepted`** (`{"status":"queued","job_id":"..."}`) so Dink's OkHttp client never times out or retries.
- Within ~10–25s, Discord receives the Dink rich embed + inline playable `.mp4` (and automatically falls back to `screenshot.png` if the `.e4d` fails or the queue overflows).

---

## Part 2: Scaling Architecture for the Embertide Team

Because TLS termination stays at the reverse proxy / edge layer and the Rust service is already cleanly separated into **Ingress (`src/server.rs`) → Queue (`src/queue.rs`) → Stateless Worker (`src/worker.rs`) → Discord Delivery (`src/discord.rs`)**, scaling up requires no rewrite of the renderer or webhook contract:

```
RuneLite (Dink + 3D Recorder)
        │ HTTPS POST /v1/dink/<route_token> (multipart: payload_json + png + .e4d)
        ▼
Edge Reverse Proxy (Cloudflare / Caddy / ALB)
        │
        ▼
Stateless HTTP Ingress Replicas  ──►  202 Accepted (<20ms)
        │
        ├──► Object Storage (R2/S3 temporary .e4d + fallback PNG, 1h TTL)
        └──► Durable Job Queue (Redis Streams / NATS JetStream / SQS)
                      │
        ┌─────────────┼─────────────┐
        ▼             ▼             ▼
  Worker Node 1  Worker Node 2  Worker Node N   (each keeps AssetStore warm in RAM)
        │             │             │
        └─────────────┴─────────────┘
                      │ Shared OpenRS2 Read-Through Mirror (NVMe / R2 / nginx)
                      ▼
        Discord Webhook API (per-webhook 429 Retry-After pacing)
```

### Key Scaling Levers
1. **Throughput & memory per worker:** With mipmaps, 3D FXAA, 4×4 OSRS minimap, and `CRF 20` enabled, a `960×540` @ 30 fps clip renders at ~16–27 fps on 2 threads (~30 fps on 4 threads in 117 HD; ~26+ fps on 2 threads in Vanilla) using ~115–180 MB peak RAM (~50 MB idle after cache trim) and 0% GPU. A dedicated 8-vCPU worker renders **~3–5 full 15s clips/minute** (~4,500–7,000 clips/day).
2. **Resolution presets & overrides:** Supports `fixed-raw` (`512×334`), `fixed` (`768×504`), `540p` (`960×540`, default), and `720p` (`1280×720`) via route config, `?res=` query params, or `payload_json.e4d_render` (strictly clamped server-side).
3. **Wednesday OSRS updates:** `OpenRs2Cache` automatically refreshes `openrs2-caches.json` when a new `cache_revision` appears and `RevisionCachePool` retains the 2 most-recent revisions in RAM while bounding disk usage (`cache_max_bytes`). At high scale, point `OPENRS2_BASE` at an internal Embertide read-through cache mirror so workers never hit `archive.openrs2.org` directly.
4. **Multi-tenant Auth evolution:**
   - **Self-hosted / Clan mode (implemented):** Per-channel SHA-256 route tokens in `config.json` + strict Discord webhook URL allowlist (zero DB, SSRF-proof).
   - **Embertide Platform mode (future drop-in):** Replace `authenticate_route` with an Embertide DB/Redis route lookup (or HMAC-signed internal call from Embertide's API) while keeping the exact same `RenderJob` worker pipeline.
