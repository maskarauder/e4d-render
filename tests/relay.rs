use axum::extract::Multipart;
use axum::http::StatusCode;
use axum::routing::post;
use axum::Router;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde_json::{json, Value};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::Mutex;

use e4d_render::cache::openrs2::OpenRs2Cache;
use e4d_render::cache::AssetStore;
use e4d_render::config::{
    generate_route_token, hash_token_hex, validate_discord_webhook_url, verify_token_hash,
    LocalWatchConfig, RequestRenderOverrides, RouteConfig, ServiceConfig,
};
use e4d_render::discord::{
    append_thread_id, build_mp4_filename, prepare_video_payload, DiscordClient,
};
use e4d_render::e4d::Recording;
use e4d_render::local_watch::{
    lookup_embertide_share_url, sanitize_public_embertide_url, LocalClipMatcher,
};
use e4d_render::queue::create_local_queue;
use e4d_render::scene::CameraConfig;
use e4d_render::server::{build_router, AppState};
use e4d_render::worker::WorkerPool;
use e4d_render::{compute_time_window, resolve_resolution_preset, RenderOptions, TrimMode};

#[test]
fn route_token_hash_and_ssrf_allowlist() {
    let tok = generate_route_token();
    assert!(tok.len() >= 40);
    let hash = hash_token_hex(&tok);
    assert_eq!(hash.len(), 64);
    assert!(verify_token_hash(&tok, &hash));
    assert!(!verify_token_hash("wrong-token", &hash));

    // Valid Discord webhook URLs pass
    assert!(validate_discord_webhook_url(
        "https://discord.com/api/webhooks/123456789012345678/abcdefghijklmnopqrstuvwxyz012345",
        false
    )
    .is_ok());
    assert!(validate_discord_webhook_url(
        "https://ptb.discord.com/api/v10/webhooks/123456789012345678/abcdefghijklmnopqrstuvwxyz012345",
        false
    )
    .is_ok());

    // SSRF / non-Discord URLs rejected when allow_insecure_upstream = false
    assert!(validate_discord_webhook_url("http://169.254.169.254/latest/meta-data/", false).is_err());
    assert!(validate_discord_webhook_url("http://127.0.0.1:8091/stats", false).is_err());
    assert!(validate_discord_webhook_url("https://evil.example/api/webhooks/123/abcdef0123456789", false).is_err());
    assert!(validate_discord_webhook_url("https://discord.com/api/channels/123/messages", false).is_err());
    assert!(validate_discord_webhook_url("https://user:pass@discord.com/api/webhooks/123/abcdef0123456789", false).is_err());

    // Localhost test server allowed ONLY when allow_insecure_upstream = true
    assert!(validate_discord_webhook_url("http://127.0.0.1:19999/webhook", true).is_ok());
    assert!(validate_discord_webhook_url("http://169.254.169.254/meta", true).is_err());
}

#[test]
fn prepare_video_payload_replaces_attachment_image_and_strips_internal_keys() {
    let dink = json!({
        "content": "",
        "type": "DEATH",
        "playerName": "Maskarauder",
        "e4d_render": { "camera": "orbit", "duration": 15 },
        "embeds": [{
            "title": "Death",
            "description": "Maskarauder has died to Jal-Xil!",
            "image": { "url": "attachment://death_maskarauder.png" },
            "thumbnail": { "url": "https://oldschool.runescape.wiki/images/Bones.png" },
            "fields": [{ "name": "Location", "value": "The Inferno" }]
        }]
    });
    let raw = serde_json::to_string(&dink).unwrap();

    // Default (keep_screenshot = false): strips attachment:// image + e4d_render, preserves thumbnail & fields
    let out = prepare_video_payload(Some(&raw), false, None);
    assert!(out.get("e4d_render").is_none());
    let emb = &out["embeds"][0];
    assert!(emb.get("image").is_none());
    assert!(emb.get("url").is_none());
    assert_eq!(emb["fields"].as_array().unwrap().len(), 1);
    assert_eq!(emb["thumbnail"]["url"], "https://oldschool.runescape.wiki/images/Bones.png");
    assert_eq!(emb["fields"][0]["value"], "The Inferno");

    // keep_screenshot = true: keeps embed image intact
    let kept = prepare_video_payload(Some(&raw), true, None);
    assert_eq!(kept["embeds"][0]["image"]["url"], "attachment://death_maskarauder.png");

    // Embertide share URL: links embed title and adds 3D Replay field (never mentions .e4d attachment)
    let linked = prepare_video_payload(
        Some(&raw),
        false,
        Some("https://embertide.gg/watch/?share=tok123"),
    );
    assert_eq!(
        linked["embeds"][0]["url"],
        "https://embertide.gg/watch/?share=tok123"
    );
    let fields = linked["embeds"][0]["fields"].as_array().unwrap();
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[1]["name"], "3D Replay");
    let field_val = fields[1]["value"].as_str().unwrap();
    assert!(field_val.contains("https://embertide.gg/watch/?share=tok123"));
    assert!(!field_val.contains(".e4d"));
}

#[test]
fn thread_id_and_filename_helpers() {
    let base = "https://discord.com/api/webhooks/123/tokenvalue0123456789";
    assert_eq!(
        append_thread_id(base, Some("987654321")),
        "https://discord.com/api/webhooks/123/tokenvalue0123456789?thread_id=987654321"
    );
    // Reject non-numeric injection attempts
    assert_eq!(append_thread_id(base, Some("123&wait=true")), base);
    assert_eq!(
        build_mp4_filename("Maskarauder", Some("death")),
        "Maskarauder_death.mp4"
    );
    assert_eq!(resolve_resolution_preset("fixed"), Some((768, 504)));
    assert_eq!(resolve_resolution_preset("fixed-raw"), Some((512, 334)));
    assert_eq!(resolve_resolution_preset("540p"), Some((960, 540)));
    assert_eq!(resolve_resolution_preset("720p"), Some((1280, 720)));
}

#[test]
fn gzip_bomb_is_rejected_by_decompression_limit() {
    // 256 KiB of zeros compresses to ~300 bytes of gzip; limit to 32 KiB must fail cleanly.
    let mut enc = GzEncoder::new(Vec::new(), Compression::best());
    enc.write_all(&vec![b' '; 256 * 1024]).unwrap();
    let gz = enc.finish().unwrap();
    assert!(gz.len() < 4096);

    let err = Recording::load_from_bytes(&gz, 32 * 1024).unwrap_err();
    let msg = format!("{:#}", err);
    assert!(
        msg.contains("exceeds limit"),
        "expected decompression limit error, got: {}",
        msg
    );
}

#[test]
fn trim_modes_preserve_tail_and_trigger() {
    let sample_ndjson = concat!(
        "{\"type\":\"mccr.header\",\"format\":\"mccr/0.1\",\"osrs\":{\"cache_revision\":242},\"place_id\":\"surface\",\"actors\":[{\"id\":\"player\",\"name\":\"Tester\"}],\"clip\":{\"title\":\"Death\",\"reason\":\"death\",\"at_s\":30.0}}\n",
        "{\"type\":\"osrs.environment\",\"elapsed_s\":45.0,\"payload\":{\"sky_color\":0}}\n"
    );
    let rec = Recording::load_from_bytes(sample_ndjson.as_bytes(), 1024 * 1024).unwrap();
    let base = RenderOptions {
        width: 960,
        height: 540,
        fps: 30,
        start_s: 0.0,
        max_duration_s: Some(15.0),
        trim_mode: TrimMode::Tail,
        camera: CameraConfig::default(),
        crf: 24,
        preset: "veryfast".into(),
        threads: Some(1),
        ffmpeg_bin: "ffmpeg".into(),
        show_hud: true,
        enable_audio: true,
        include_voice: true,
        voice_audio: None,
        thumbnail_image: None,
        cache_id_override: None,
        dump_frame_png: None,
        deadline: None,
        render_timeout: None,
        low_priority: false,
        graphics: Default::default(),
    };

    let (s_tail, e_tail) = compute_time_window(&rec, &base);
    assert!((s_tail - 30.0).abs() < 1e-6 && (e_tail - 45.0).abs() < 1e-6);

    let mut trig = base.clone();
    trig.trim_mode = TrimMode::AroundTrigger;
    let (s_tr, e_tr) = compute_time_window(&rec, &trig);
    assert!((e_tr - 33.5).abs() < 1e-6 && (s_tr - 18.5).abs() < 1e-6);

    let mut start = base.clone();
    start.trim_mode = TrimMode::Start;
    start.start_s = 5.0;
    let (s_st, e_st) = compute_time_window(&rec, &start);
    assert!((s_st - 5.0).abs() < 1e-6 && (e_st - 20.0).abs() < 1e-6);
}

#[derive(Debug, Clone)]
struct CapturedDiscordPost {
    payload_json: Option<Value>,
    files: Vec<(String, String, String, Vec<u8>)>, // (field, filename, content_type, bytes)
}

#[tokio::test]
async fn end_to_end_webhook_relay_passthrough_fallback_and_real_render() {
    // 1. Start mock Discord webhook receiver on 127.0.0.1:0
    let received: Arc<Mutex<Vec<CapturedDiscordPost>>> = Arc::new(Mutex::new(Vec::new()));
    let recv_clone = Arc::clone(&received);
    let mock_discord = Router::new().route(
        "/mock-webhook",
        post(move |mut mp: Multipart| {
            let store = Arc::clone(&recv_clone);
            async move {
                let mut payload_json = None;
                let mut files = Vec::new();
                while let Ok(Some(field)) = mp.next_field().await {
                    let name = field.name().unwrap_or("").to_string();
                    let fname = field.file_name().unwrap_or("").to_string();
                    let ct = field.content_type().unwrap_or("").to_string();
                    let bytes = field.bytes().await.unwrap_or_default().to_vec();
                    if name == "payload_json" {
                        payload_json = serde_json::from_slice(&bytes).ok();
                    } else {
                        files.push((name, fname, ct, bytes));
                    }
                }
                store.lock().await.push(CapturedDiscordPost {
                    payload_json,
                    files,
                });
                StatusCode::NO_CONTENT
            }
        }),
    );

    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(mock_listener, mock_discord).await;
    });

    // 2. Start real e4d-render relay server + worker pool
    let route_token = generate_route_token();
    let mut cfg = ServiceConfig {
        allow_insecure_upstream: true,
        cache_dir: ".e4d-cache".into(),
        routes: vec![RouteConfig {
            id: "test-clan".into(),
            token_sha256: hash_token_hex(&route_token),
            discord_webhook_url: format!("http://{}/mock-webhook", mock_addr),
            render: None,
        }],
        ..ServiceConfig::default()
    };
    cfg.worker.concurrency = 1;
    cfg.worker.max_queue = 8;
    cfg.worker.render_threads = 2;
    cfg.defaults.width = 768;
    cfg.defaults.height = 504;
    cfg.defaults.fps = 24;
    cfg.defaults.max_duration_s = 3.0;
    cfg.validate().unwrap();

    let cfg_arc = Arc::new(cfg);
    let (q_tx, q_rx) = create_local_queue(cfg_arc.worker.max_queue);
    let discord = Arc::new(DiscordClient::new().unwrap());
    let _workers = WorkerPool::spawn(Arc::clone(&cfg_arc), q_rx, Arc::clone(&discord));
    let app = build_router(Arc::new(AppState::new(
        cfg_arc,
        q_tx.clone(),
        discord,
        None,
    )));

    let relay_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let relay_addr = relay_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(relay_listener, app).await;
    });

    let client = reqwest::Client::new();
    let base = format!("http://{}", relay_addr);

    // 3a. Health & readiness
    let hz = client.get(format!("{}/healthz", base)).send().await.unwrap();
    assert_eq!(hz.status(), 200);
    let rz = client.get(format!("{}/readyz", base)).send().await.unwrap();
    assert_eq!(rz.status(), 200);

    // 3b. Bad route token -> 401
    let unauth = client
        .post(format!("{}/v1/dink/invalid-token-0123456789", base))
        .json(&json!({"content": "hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), 401);

    // 3c. Normal Dink multipart (PNG screenshot only, NO .e4d) -> passthrough
    let fake_png = b"\x89PNG\r\n\x1a\nfake-png-bytes".to_vec();
    let dink_payload = json!({
        "type": "LOOT",
        "playerName": "Maskarauder",
        "embeds": [{
            "title": "Loot Drop",
            "description": "Received Twisted bow!",
            "image": { "url": "attachment://loot.png" }
        }]
    });
    let form_pass = reqwest::multipart::Form::new()
        .text("payload_json", dink_payload.to_string())
        .part(
            "file",
            reqwest::multipart::Part::bytes(fake_png.clone())
                .file_name("loot.png")
                .mime_str("image/png")
                .unwrap(),
        );
    let resp = client
        .post(format!("{}/v1/dink/{}", base, route_token))
        .multipart(form_pass)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 202);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["status"], "passthrough");

    wait_for_posts(&received, 1, Duration::from_secs(5)).await;
    {
        let posts = received.lock().await;
        assert_eq!(posts[0].files.len(), 1);
        assert_eq!(posts[0].files[0].1, "loot.png");
        assert_eq!(
            posts[0].payload_json.as_ref().unwrap()["embeds"][0]["image"]["url"],
            "attachment://loot.png"
        );
    }

    // 3d. Corrupt .e4d + screenshot -> fallback delivers Dink screenshot!
    let form_corrupt = reqwest::multipart::Form::new()
        .text("payload_json", dink_payload.to_string())
        .part(
            "file",
            reqwest::multipart::Part::bytes(fake_png.clone())
                .file_name("loot.png")
                .mime_str("image/png")
                .unwrap(),
        )
        .part(
            "e4d",
            reqwest::multipart::Part::bytes(b"\x1f\x8bnot-actually-valid-gzip".to_vec())
                .file_name("broken.e4d")
                .mime_str("application/gzip")
                .unwrap(),
        );
    let resp = client
        .post(format!("{}/v1/dink/{}", base, route_token))
        .multipart(form_corrupt)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 202);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["status"], "queued");

    wait_for_posts(&received, 2, Duration::from_secs(10)).await;
    {
        let posts = received.lock().await;
        assert_eq!(posts[1].files[0].1, "loot.png");
    }

    // 3e. Real .e4d end-to-end render + Discord MP4 delivery (when E4D_TEST_CLIP is set)
    if let Some(sample_clip) = std::env::var_os("E4D_TEST_CLIP")
        .map(PathBuf::from)
        .filter(|p| p.exists())
    {
        let e4d_bytes = std::fs::read(&sample_clip).unwrap();
        let death_payload = json!({
            "type": "DEATH",
            "playerName": "Maskarauder",
            "e4d_render": { "camera": "follow", "duration": 2.0 },
            "embeds": [{
                "title": "Death",
                "description": "Maskarauder has died!",
                "image": { "url": "attachment://death.png" }
            }]
        });
        let form_real = reqwest::multipart::Form::new()
            .text("payload_json", death_payload.to_string())
            .part(
                "file",
                reqwest::multipart::Part::bytes(fake_png)
                    .file_name("death.png")
                    .mime_str("image/png")
                    .unwrap(),
            )
            .part(
                "e4d",
                reqwest::multipart::Part::bytes(e4d_bytes)
                    .file_name("clip.e4d")
                    .mime_str("application/gzip")
                    .unwrap(),
            );
        let resp = client
            .post(format!("{}/v1/dink/{}?res=fixed", base, route_token))
            .multipart(form_real)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 202);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["status"], "queued");

        wait_for_posts(&received, 3, Duration::from_secs(30)).await;
        let posts = received.lock().await;
        let post3 = &posts[2];
        assert_eq!(post3.files.len(), 1, "expected MP4 only (never attach raw .e4d)");
        let (field, fname, ct, mp4_bytes) = &post3.files[0];
        assert_eq!(field, "files[0]");
        assert!(fname.ends_with(".mp4"), "expected .mp4 filename, got {}", fname);
        assert_eq!(ct, "video/mp4");
        assert!(mp4_bytes.len() > 2000, "MP4 too small: {} bytes", mp4_bytes.len());
        assert_eq!(&mp4_bytes[4..8], b"ftyp", "missing ISO BMFF ftyp header");
        // Embed image attachment:// should have been stripped, while title/description stay intact
        let pjson = post3.payload_json.as_ref().unwrap();
        assert!(pjson.get("e4d_render").is_none());
        assert!(pjson["embeds"][0].get("image").is_none());
        assert_eq!(pjson["embeds"][0]["title"], "Death");
    }

    // Exercise RequestRenderOverrides clamping directly too
    let ov = RequestRenderOverrides {
        width: Some(9999),
        height: Some(9999),
        fps: Some(240),
        max_duration_s: Some(999.0),
        ..Default::default()
    };
    let eff = ServiceConfig {
        routes: vec![RouteConfig {
            id: "r".into(),
            token_sha256: hash_token_hex(&route_token),
            discord_webhook_url: "https://discord.com/api/webhooks/123/abcdef0123456789".into(),
            render: None,
        }],
        ..Default::default()
    };
    let resolved = eff.resolve_job_settings(&eff.routes[0], &ov);
    assert!(resolved.render.width <= 1280);
    assert!(resolved.render.height <= 720);
    assert!(resolved.render.fps <= 30);
    assert!(resolved.render.max_duration_s.unwrap() <= 30.0);
}

async fn wait_for_posts(
    received: &Arc<Mutex<Vec<CapturedDiscordPost>>>,
    expected: usize,
    timeout: Duration,
) {
    let start = tokio::time::Instant::now();
    loop {
        if received.lock().await.len() >= expected {
            return;
        }
        if start.elapsed() > timeout {
            panic!(
                "timed out waiting for {} mock Discord posts (got {})",
                expected,
                received.lock().await.len()
            );
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn asset_store_trim_heavy_caches_evicts_heavy_and_keeps_configs() {
    let cache_dir = PathBuf::from(".e4d-cache");
    if !cache_dir.exists() {
        return;
    }
    let raw = OpenRs2Cache::open_for_revision(&cache_dir, 242, None).unwrap();
    let assets = AssetStore::new(raw);
    assets.warm_configs().unwrap();

    // Load a sprite group (Index 8) and a hitsplat def (Index 2).
    assert!(assets.sprites(440).is_some());
    assert!(assets.hitsplat(16).is_some());

    let evicted = assets.trim_heavy_caches();
    assert!(
        evicted >= 2,
        "expected >=2 heavy cache entries evicted (sprites + raw/archive), got {}",
        evicted
    );

    // Config definitions remain warm and sprites reload seamlessly from local disk cache.
    assert!(assets.hitsplat(16).is_some());
    assert!(assets.sprites(440).is_some());
}

#[tokio::test]
async fn local_watch_auto_pairs_delayed_clip_and_falls_back_when_none() {
    let Some(sample_clip) = std::env::var_os("E4D_TEST_CLIP")
        .map(PathBuf::from)
        .filter(|p| p.exists())
    else {
        return;
    };

    let watch_dir = std::env::temp_dir().join(format!(
        "e4d-watch-test-{}",
        e4d_render::queue::RenderJob::generate_id()
    ));
    std::fs::create_dir_all(&watch_dir).unwrap();
    let _watch_guard = TempDirGuard(watch_dir.clone());

    // Mock Discord receiver
    let received: Arc<Mutex<Vec<CapturedDiscordPost>>> = Arc::new(Mutex::new(Vec::new()));
    let recv_clone = Arc::clone(&received);
    let mock_discord = Router::new().route(
        "/mock-webhook",
        post(move |mut mp: Multipart| {
            let store = Arc::clone(&recv_clone);
            async move {
                let mut payload_json = None;
                let mut files = Vec::new();
                while let Ok(Some(field)) = mp.next_field().await {
                    let name = field.name().unwrap_or("").to_string();
                    let fname = field.file_name().unwrap_or("").to_string();
                    let ct = field.content_type().unwrap_or("").to_string();
                    let bytes = field.bytes().await.unwrap_or_default().to_vec();
                    if name == "payload_json" {
                        payload_json = serde_json::from_slice(&bytes).ok();
                    } else {
                        files.push((name, fname, ct, bytes));
                    }
                }
                store.lock().await.push(CapturedDiscordPost {
                    payload_json,
                    files,
                });
                StatusCode::NO_CONTENT
            }
        }),
    );
    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(mock_listener, mock_discord).await;
    });

    // Relay server with local_watch enabled (2s wait window for fast tests)
    let route_token = generate_route_token();
    let mut cfg = ServiceConfig {
        allow_insecure_upstream: true,
        cache_dir: ".e4d-cache".into(),
        local_watch: LocalWatchConfig {
            dir: Some(watch_dir.to_string_lossy().to_string()),
            wait_secs: 2,
            lookback_secs: 5,
            clips_only: true,
        },
        routes: vec![RouteConfig {
            id: "local-runelite".into(),
            token_sha256: hash_token_hex(&route_token),
            discord_webhook_url: format!("http://{}/mock-webhook", mock_addr),
            render: None,
        }],
        ..ServiceConfig::default()
    };
    cfg.worker.concurrency = 1;
    cfg.worker.max_queue = 4;
    cfg.worker.render_threads = 2;
    cfg.worker.low_priority = true;
    cfg.worker.trim_heavy_caches_after_job = true;
    cfg.defaults.width = 512;
    cfg.defaults.height = 334;
    cfg.defaults.fps = 24;
    cfg.defaults.max_duration_s = 1.5;
    cfg.validate().unwrap();

    let cfg_arc = Arc::new(cfg);
    let (q_tx, q_rx) = create_local_queue(cfg_arc.worker.max_queue);
    let discord = Arc::new(DiscordClient::new().unwrap());
    let watcher = LocalClipMatcher::from_config(
        &cfg_arc.local_watch,
        cfg_arc.worker.max_e4d_compressed_bytes,
        cfg_arc.worker.max_e4d_decompressed_bytes,
    )
    .map(Arc::new);
    assert!(watcher.is_some());
    let _workers = WorkerPool::spawn(Arc::clone(&cfg_arc), q_rx, Arc::clone(&discord));
    let app = build_router(Arc::new(AppState::new(
        cfg_arc,
        q_tx.clone(),
        discord,
        watcher,
    )));
    let relay_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let relay_addr = relay_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(relay_listener, app).await;
    });

    let client = reqwest::Client::new();
    let base = format!("http://{}", relay_addr);
    let fake_png = b"\x89PNG\r\n\x1a\nfake-png-bytes".to_vec();

    // 1. Stock Dink webhook arrives with NO .e4d attached -> returns pairing_local_clip immediately.
    let dink_death = json!({
        "type": "DEATH",
        "playerName": "Maskarauder",
        "embeds": [{
            "title": "Death",
            "description": "Maskarauder has died!",
            "image": { "url": "attachment://death.png" }
        }]
    });
    let form1 = reqwest::multipart::Form::new()
        .text("payload_json", dink_death.to_string())
        .part(
            "file",
            reqwest::multipart::Part::bytes(fake_png.clone())
                .file_name("death.png")
                .mime_str("image/png")
                .unwrap(),
        );
    let resp1 = client
        .post(format!("{}/v1/dink/{}", base, route_token))
        .multipart(form1)
        .send()
        .await
        .unwrap();
    assert_eq!(resp1.status(), 202);
    let body1: Value = resp1.json().await.unwrap();
    assert_eq!(body1["status"], "pairing_local_clip");

    // Simulate Embertide flushing a freshly written clip 350ms after Dink fired
    // AND updating clip-links.json with the public Embertide 3D viewer URL.
    tokio::time::sleep(Duration::from_millis(350)).await;
    let clip_name = "osrs-20261229-2215-maskarauder-clip-death-test1.e4d";
    let clip_dest = watch_dir.join(clip_name);
    let raw_clip = std::fs::read(&sample_clip).unwrap();
    std::fs::write(&clip_dest, &raw_clip).unwrap();
    let future_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
        + 86_400_000;
    let clip_links = json!({
        "links": [{
            "name": clip_name,
            "title": "Death",
            "seconds": 25.0,
            "url": "https://embertide.gg/watch/?share=liveTestShareToken",
            "expires_at": future_ms,
            "recording_id": "rec-1",
            "owner_key": "DO-NOT-LEAK-SECRET"
        }]
    });
    std::fs::write(
        watch_dir.join("clip-links.json"),
        serde_json::to_vec(&clip_links).unwrap(),
    )
    .unwrap();

    wait_for_posts(&received, 1, Duration::from_secs(30)).await;
    {
        let posts = received.lock().await;
        // Only the MP4 is attached; the 3D replay is linked cleanly via Embertide.
        assert_eq!(posts[0].files.len(), 1, "expected MP4 only");
        assert_eq!(posts[0].files[0].2, "video/mp4");
        assert!(posts[0].files[0].1.ends_with(".mp4"));
        assert_eq!(&posts[0].files[0].3[4..8], b"ftyp");
        let pjson = posts[0].payload_json.as_ref().unwrap();
        assert_eq!(
            pjson["embeds"][0]["url"],
            "https://embertide.gg/watch/?share=liveTestShareToken"
        );
        let field_val = pjson["embeds"][0]["fields"][0]["value"].as_str().unwrap();
        assert!(field_val.contains("https://embertide.gg/watch/?share=liveTestShareToken"));
        assert!(!field_val.contains(".e4d"));
        assert!(!field_val.contains("DO-NOT-LEAK-SECRET"));
    }

    // 2. Second stock Dink webhook (no new clip written): must NOT re-claim the previous clip,
    //    and must fall back to passing through the original Dink PNG after wait_secs.
    let dink_quest = json!({
        "type": "QUEST",
        "playerName": "Maskarauder",
        "embeds": [{
            "title": "Quest Complete",
            "image": { "url": "attachment://quest.png" }
        }]
    });
    let form2 = reqwest::multipart::Form::new()
        .text("payload_json", dink_quest.to_string())
        .part(
            "file",
            reqwest::multipart::Part::bytes(fake_png.clone())
                .file_name("quest.png")
                .mime_str("image/png")
                .unwrap(),
        );
    let resp2 = client
        .post(format!("{}/v1/dink/{}", base, route_token))
        .multipart(form2)
        .send()
        .await
        .unwrap();
    assert_eq!(resp2.status(), 202);
    wait_for_posts(&received, 2, Duration::from_secs(8)).await;
    {
        let posts = received.lock().await;
        assert_eq!(posts[1].files[0].1, "quest.png");
        assert_eq!(posts[1].files[0].2, "image/png");
    }

    // 3. `?watch=0` bypasses local pairing immediately and returns `"status": "passthrough"`.
    let form3 = reqwest::multipart::Form::new()
        .text("payload_json", dink_quest.to_string())
        .part(
            "file",
            reqwest::multipart::Part::bytes(fake_png)
                .file_name("instant.png")
                .mime_str("image/png")
                .unwrap(),
        );
    let resp3 = client
        .post(format!("{}/v1/dink/{}?watch=0", base, route_token))
        .multipart(form3)
        .send()
        .await
        .unwrap();
    assert_eq!(resp3.status(), 202);
    let body3: Value = resp3.json().await.unwrap();
    assert_eq!(body3["status"], "passthrough");
    wait_for_posts(&received, 3, Duration::from_secs(3)).await;
    {
        let posts = received.lock().await;
        assert_eq!(posts[2].files[0].1, "instant.png");
    }
}

#[test]
fn quickstart_setup_only_creates_desktop_config_and_reuses_url() {
    let dir = std::env::temp_dir().join(format!(
        "e4d-quickstart-test-{}",
        e4d_render::queue::RenderJob::generate_id()
    ));
    let _guard = TempDirGuard(dir.clone());
    let cfg_path = dir.join("config.json");
    let watch_dir = dir.join("clips");
    std::fs::create_dir_all(&watch_dir).unwrap();

    let bin = env!("CARGO_BIN_EXE_e4d-render");
    let webhook =
        "https://discord.com/api/webhooks/123456789012345678/abcdefghijklmnopqrstuvwxyz012345";

    let out1 = std::process::Command::new(bin)
        .args([
            "quickstart",
            "--setup-only",
            "--config",
            &cfg_path.to_string_lossy(),
            "--discord-webhook",
            webhook,
            "--watch-dir",
            &watch_dir.to_string_lossy(),
            "--port",
            "18092",
        ])
        .output()
        .expect("run e4d-render quickstart first time");
    assert!(
        out1.status.success(),
        "quickstart run 1 failed: stderr={}",
        String::from_utf8_lossy(&out1.stderr)
    );

    let cfg = ServiceConfig::load(&cfg_path).unwrap();
    assert_eq!(cfg.listen, "127.0.0.1:18092");
    assert!(cfg.worker.low_priority);
    assert!(cfg.worker.trim_heavy_caches_after_job);
    assert_eq!(cfg.worker.max_queue, 8);
    assert_eq!(cfg.worker.render_threads, 2);
    assert_eq!(
        cfg.local_watch.dir.as_deref(),
        Some(watch_dir.to_string_lossy().as_ref())
    );

    let saved_url1 = std::fs::read_to_string(dir.join("dink-url.txt"))
        .unwrap()
        .trim()
        .to_string();
    assert!(saved_url1.starts_with("http://127.0.0.1:18092/v1/dink/"));

    // Second run without --discord-webhook reuses the existing config & Dink URL verbatim.
    let out2 = std::process::Command::new(bin)
        .args([
            "quickstart",
            "--setup-only",
            "--config",
            &cfg_path.to_string_lossy(),
        ])
        .output()
        .expect("run e4d-render quickstart second time");
    assert!(
        out2.status.success(),
        "quickstart run 2 failed: stderr={}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    assert!(
        stdout2.contains(&saved_url1),
        "expected saved URL '{}' in stdout:\n{}",
        saved_url1,
        stdout2
    );
}

#[test]
fn quickstart_port_fallback_avoids_busy_port_and_persists_url() {
    // 1. Direct unit check of `bind_listener_with_fallback` when preferred port is already held.
    let occupied = std::net::TcpListener::bind("127.0.0.1:0").expect("bind dummy busy port");
    let busy_addr = occupied.local_addr().unwrap();
    let (fallback_listener, actual_addr, first_err) =
        e4d_render::server::bind_listener_with_fallback(busy_addr)
            .expect("fallback bind should succeed");
    assert_ne!(actual_addr.port(), busy_addr.port());
    assert!(first_err.is_some(), "expected initial bind error to be reported");
    drop(fallback_listener);

    // 2. End-to-end `quickstart --setup-only --port <busy>` switches ports, saves config.json
    //    and dink-url.txt with the working port, and prints a fallback notice.
    let dir = std::env::temp_dir().join(format!(
        "e4d-port-fallback-test-{}",
        e4d_render::queue::RenderJob::generate_id()
    ));
    let _guard = TempDirGuard(dir.clone());
    let cfg_path = dir.join("config.json");
    let watch_dir = dir.join("clips");
    std::fs::create_dir_all(&watch_dir).unwrap();

    let bin = env!("CARGO_BIN_EXE_e4d-render");
    let webhook =
        "https://discord.com/api/webhooks/123456789012345678/abcdefghijklmnopqrstuvwxyz012345";
    let busy_port_str = busy_addr.port().to_string();

    let out = std::process::Command::new(bin)
        .args([
            "quickstart",
            "--setup-only",
            "--config",
            &cfg_path.to_string_lossy(),
            "--discord-webhook",
            webhook,
            "--watch-dir",
            &watch_dir.to_string_lossy(),
            "--port",
            &busy_port_str,
        ])
        .output()
        .expect("run e4d-render quickstart on occupied port");
    assert!(
        out.status.success(),
        "quickstart port fallback failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let cfg = ServiceConfig::load(&cfg_path).unwrap();
    assert_ne!(cfg.listen, busy_addr.to_string());
    let saved_url = std::fs::read_to_string(dir.join("dink-url.txt"))
        .unwrap()
        .trim()
        .to_string();
    assert!(
        saved_url.starts_with(&format!("http://{}/v1/dink/", cfg.listen)),
        "expected saved URL '{}' to match fallback listen '{}'",
        saved_url,
        cfg.listen
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains(&saved_url), "stdout missing fallback URL:\n{}", stdout);
    assert!(
        stdout.contains("Automatically switched to"),
        "stdout missing fallback notice:\n{}",
        stdout
    );
}

#[test]
fn embertide_clip_links_lookup_sanitizes_and_skips_expired() {
    let dir = std::env::temp_dir().join(format!(
        "e4d-links-test-{}",
        e4d_render::queue::RenderJob::generate_id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let _guard = TempDirGuard(dir.clone());

    let future_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
        + 3_600_000;
    let links_json = json!({
        "links": [
            {
                "name": "active-clip.e4d",
                "title": "Inferno",
                "seconds": 25.0,
                "url": "https://embertide.gg/watch/?share=validTok&key=PRIVATE_SECRET#claim=secret",
                "expires_at": future_ms,
                "owner_key": "PRIVATE_SECRET"
            },
            {
                "name": "expired-clip.e4d",
                "title": "Old",
                "seconds": 10.0,
                "url": "https://embertide.gg/watch/?share=oldTok",
                "expires_at": 1000
            },
            {
                "name": "evil-clip.e4d",
                "title": "Bad",
                "seconds": 10.0,
                "url": "https://evil.example/watch/?share=bad",
                "expires_at": future_ms
            }
        ]
    });
    std::fs::write(
        dir.join("clip-links.json"),
        serde_json::to_vec(&links_json).unwrap(),
    )
    .unwrap();

    let active = lookup_embertide_share_url(&dir, "active-clip.e4d").unwrap();
    assert_eq!(active, "https://embertide.gg/watch/?share=validTok");
    assert!(!active.contains("PRIVATE_SECRET"));
    assert!(!active.contains("claim="));

    assert!(lookup_embertide_share_url(&dir, "expired-clip.e4d").is_none());
    assert!(lookup_embertide_share_url(&dir, "evil-clip.e4d").is_none());
    assert!(lookup_embertide_share_url(&dir, "missing.e4d").is_none());

    assert_eq!(
        sanitize_public_embertide_url("https://www.embertide.gg/watch/?share=abc"),
        Some("https://www.embertide.gg/watch/?share=abc".into())
    );
    assert_eq!(
        sanitize_public_embertide_url("https://embertide.gg/r/sAbCdEfGhIjKlMnOpQrStUvWxYz012345"),
        Some("https://embertide.gg/r/sAbCdEfGhIjKlMnOpQrStUvWxYz012345".into())
    );
    assert!(sanitize_public_embertide_url("http://embertide.gg/watch/?share=abc").is_none());
    assert!(sanitize_public_embertide_url("https://embertide.gg:8443/watch/?share=abc").is_none());
}

#[test]
fn local_watch_completeness_respects_decompression_limit() {
    use e4d_render::local_watch::is_complete_e4d_payload_with_limit;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
    let mut big = String::from("{\"type\":\"mccr.header\",\"pad\":\"");
    big.push_str(&"a".repeat(200_000));
    big.push_str("\"}\n");
    enc.write_all(big.as_bytes()).unwrap();
    let gz = enc.finish().unwrap();

    assert!(is_complete_e4d_payload_with_limit(&gz, 512 * 1024));
    assert!(!is_complete_e4d_payload_with_limit(&gz, 64 * 1024));
}

#[tokio::test]
async fn relay_returns_429_when_background_task_semaphore_is_saturated() {
    let route_token = generate_route_token();
    let cfg = ServiceConfig {
        allow_insecure_upstream: true,
        cache_dir: ".e4d-cache".into(),
        routes: vec![RouteConfig {
            id: "sem-test".into(),
            token_sha256: hash_token_hex(&route_token),
            discord_webhook_url: "http://127.0.0.1:9/unreachable".into(),
            render: None,
        }],
        ..ServiceConfig::default()
    };
    cfg.validate().unwrap();

    let cfg_arc = Arc::new(cfg);
    let (q_tx, _q_rx) = create_local_queue(cfg_arc.worker.max_queue);
    let discord = Arc::new(DiscordClient::new().unwrap());
    let state = Arc::new(AppState::new(cfg_arc, q_tx, discord, None));
    // Acquire all background permits to simulate saturation.
    let total = state.bg_semaphore.available_permits();
    let _held = state
        .bg_semaphore
        .clone()
        .acquire_many_owned(total as u32)
        .await
        .unwrap();

    let app = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{}/v1/dink/{}", addr, route_token))
        .json(&json!({"content": "burst"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 429);
}

#[test]
fn autostart_generators_escape_paths_and_reject_unsafe_chars() {
    use e4d_render::autostart::{
        build_windows_run_command, render_linux_desktop_entry, render_linux_systemd_user_unit,
        render_macos_launch_agent_plist,
    };
    use std::path::Path;

    let exe = Path::new(r"C:\Program Files\e4d-render\e4d-render.exe");
    let cfg = Path::new(r"C:\Users\Alice & Bob\AppData\Roaming\e4d-render\config.json");
    let log = Path::new(r"/Users/Alice & Bob/Library/Logs/e4d-render.log");

    let win = build_windows_run_command(exe, None).unwrap();
    assert_eq!(
        win,
        r#""C:\Program Files\e4d-render\e4d-render.exe" quickstart --background"#
    );
    let win_cfg = build_windows_run_command(exe, Some(cfg)).unwrap();
    assert!(win_cfg.contains("--config \"C:\\Users\\Alice & Bob\\AppData\\Roaming\\e4d-render\\config.json\""));

    let plist = render_macos_launch_agent_plist(
        Path::new("/Applications/e4d-render"),
        Some(Path::new("/Users/A&B/config.json")),
        log,
    )
    .unwrap();
    assert!(plist.contains("io.github.maskarauder.e4d-render"));
    assert!(plist.contains("<string>--background</string>"));
    assert!(plist.contains("Alice &amp; Bob"));
    assert!(plist.contains("/Users/A&amp;B/config.json"));

    let unit = render_linux_systemd_user_unit(Path::new("/usr/local/bin/e4d-render"), None).unwrap();
    assert!(unit.contains("ExecStart=\"/usr/local/bin/e4d-render\" quickstart --background"));
    assert!(unit.contains("Restart=on-failure"));

    let desktop = render_linux_desktop_entry(Path::new("/usr/local/bin/e4d-render"), None).unwrap();
    assert!(desktop.contains("X-GNOME-Autostart-enabled=true"));
    assert!(desktop.contains("Terminal=false"));

    // Control chars or embedded quotes must be rejected to prevent command/XML injection.
    assert!(build_windows_run_command(Path::new("bad\"path.exe"), None).is_err());
    assert!(build_windows_run_command(Path::new("bad\npath.exe"), None).is_err());
}

#[tokio::test]
async fn local_watch_follows_recording_folder_txt_and_matches_clip_dink() {
    use e4d_render::local_watch::resolve_recording_subfolder;

    let root = std::env::temp_dir().join(format!(
        "e4d-subfolder-test-{}",
        e4d_render::queue::RenderJob::generate_id()
    ));
    let sub = root.join("clips").join("dink");
    std::fs::create_dir_all(&sub).unwrap();
    let _guard = TempDirGuard(root.clone());

    // Traversal and absolute paths must be rejected.
    for bad in ["../outside", "clips/../outside", "clips/./dink", r"clips\dink", "C:/evil", "/etc"] {
        std::fs::write(root.join("recording-folder.txt"), bad).unwrap();
        assert!(
            resolve_recording_subfolder(&root).is_none(),
            "expected '{}' to be rejected",
            bad
        );
    }

    // Valid relative subfolder resolves cleanly and LocalClipMatcher pairs `-clip-dink-` files inside it.
    std::fs::write(root.join("recording-folder.txt"), "clips/dink\n").unwrap();
    assert_eq!(resolve_recording_subfolder(&root), Some(sub.clone()));

    let clip_path = sub.join("osrs-20261230-1615-maskarauder-clip-dink-abcd1234.e4d");
    std::fs::write(
        &clip_path,
        b"{\"type\":\"mccr.header\",\"elapsed_s\":0.0}\n",
    )
    .unwrap();

    let matcher = LocalClipMatcher::new(
        root.clone(),
        Duration::from_millis(400),
        Duration::from_secs(10),
        true,
        5 * 1024 * 1024,
        32 * 1024 * 1024,
    );
    let payload = json!({"type": "COMBAT_ACHIEVEMENT", "playerName": "Maskarauder"}).to_string();
    let (matched_path, bytes) = matcher
        .wait_for_matching_clip(Some(&payload))
        .await
        .expect("should find -clip-dink- inside recording-folder.txt subfolder");
    assert_eq!(matched_path, clip_path);
    assert!(!bytes.is_empty());
}

#[test]
fn updater_semver_checksums_url_allowlist_and_extractors() {
    use e4d_render::updater::{
        extract_file_from_tar_gz, extract_file_from_zip, lookup_sha256_in_checksums, parse_semver,
        validate_release_download_url, verify_sha256_hex,
    };
    use flate2::write::{DeflateEncoder, GzEncoder};
    use flate2::{Compression, Crc};
    use std::io::Write;

    assert_eq!(parse_semver("v0.2.0"), Some((0, 2, 0)));
    assert_eq!(parse_semver("0.1.3"), Some((0, 1, 3)));
    assert!(parse_semver("v0.2.0-rc1").is_none());
    assert!(parse_semver("0.2.0").unwrap() > parse_semver("0.1.3").unwrap());

    // Strict GitHub release download URL allowlist
    assert!(validate_release_download_url(
        "https://github.com/maskarauder/e4d-render/releases/download/v0.2.0/e4d-render-v0.2.0-windows-x86_64.zip"
    )
    .is_ok());
    assert!(validate_release_download_url(
        "https://github.com/evil/e4d-render/releases/download/v0.2.0/e4d-render.zip"
    )
    .is_err());
    assert!(validate_release_download_url(
        "http://github.com/maskarauder/e4d-render/releases/download/v0.2.0/e4d-render.zip"
    )
    .is_err());

    // SHA256SUMS.txt lookup & constant-time verification
    let payload = b"signed-binary-payload-bytes";
    let expected_hex = {
        use sha2::{Digest, Sha256};
        Sha256::digest(payload)
            .iter()
            .map(|b| format!("{:02x}", b))
            .collect::<String>()
    };
    let sums = format!(
        "{}  e4d-render-v0.2.0-windows-x86_64.zip\n0000000000000000000000000000000000000000000000000000000000000000  other.tar.gz\n",
        expected_hex
    );
    let found = lookup_sha256_in_checksums(&sums, "e4d-render-v0.2.0-windows-x86_64.zip").unwrap();
    assert_eq!(found, expected_hex);
    assert!(verify_sha256_hex(payload, &found));
    assert!(!verify_sha256_hex(b"tampered", &found));

    // Build a minimal valid Deflate ZIP archive containing `e4d-render.exe`
    let build_zip = |entry_name: &str, data: &[u8]| -> Vec<u8> {
        let mut crc = Crc::new();
        crc.update(data);
        let crc32 = crc.sum();
        let mut def = DeflateEncoder::new(Vec::new(), Compression::default());
        def.write_all(data).unwrap();
        let comp = def.finish().unwrap();

        let mut zip = Vec::new();
        // Local file header
        zip.extend_from_slice(b"PK\x03\x04");
        zip.extend_from_slice(&20u16.to_le_bytes()); // version needed
        zip.extend_from_slice(&0u16.to_le_bytes()); // flags
        zip.extend_from_slice(&8u16.to_le_bytes()); // deflate
        zip.extend_from_slice(&0u32.to_le_bytes()); // mod time/date
        zip.extend_from_slice(&crc32.to_le_bytes());
        zip.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(entry_name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes()); // extra len
        zip.extend_from_slice(entry_name.as_bytes());
        zip.extend_from_slice(&comp);

        let cd_offset = zip.len() as u32;
        // Central directory header
        zip.extend_from_slice(b"PK\x01\x02");
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&8u16.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&crc32.to_le_bytes());
        zip.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(data.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(entry_name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes()); // local header offset
        zip.extend_from_slice(entry_name.as_bytes());
        let cd_size = (zip.len() as u32) - cd_offset;

        // End of central directory
        zip.extend_from_slice(b"PK\x05\x06");
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&cd_size.to_le_bytes());
        zip.extend_from_slice(&cd_offset.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip
    };

    let good_zip = build_zip("e4d-render.exe", payload);
    let extracted_zip = extract_file_from_zip(&good_zip, "e4d-render.exe", 1024).unwrap();
    assert_eq!(extracted_zip, payload);
    assert!(extract_file_from_zip(&good_zip, "e4d-render.exe", 8).is_err());

    let traversal_zip = build_zip("../e4d-render.exe", payload);
    assert!(extract_file_from_zip(&traversal_zip, "e4d-render.exe", 1024).is_err());

    // Build a minimal valid TAR.GZ archive containing `e4d-render-v0.2.0/e4d-render`
    let build_tgz = |entry_name: &str, data: &[u8]| -> Vec<u8> {
        let mut hdr = [0u8; 512];
        hdr[..entry_name.len()].copy_from_slice(entry_name.as_bytes());
        hdr[100..108].copy_from_slice(b"0000755\0");
        let sz = format!("{:011o}\0", data.len());
        hdr[124..136].copy_from_slice(sz.as_bytes());
        hdr[156] = b'0';

        let mut tar = Vec::new();
        tar.extend_from_slice(&hdr);
        tar.extend_from_slice(data);
        let rem = data.len() % 512;
        if rem != 0 {
            tar.extend(std::iter::repeat_n(0u8, 512 - rem));
        }
        tar.extend(std::iter::repeat_n(0u8, 1024));

        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(&tar).unwrap();
        gz.finish().unwrap()
    };

    let good_tgz = build_tgz("e4d-render-v0.2.0/e4d-render", payload);
    let extracted_tgz = extract_file_from_tar_gz(&good_tgz, "e4d-render", 1024).unwrap();
    assert_eq!(extracted_tgz, payload);
    assert!(extract_file_from_tar_gz(&good_tgz, "e4d-render", 8).is_err());

    let bad_tgz = build_tgz("../e4d-render", payload);
    assert!(extract_file_from_tar_gz(&bad_tgz, "e4d-render", 1024).is_err());
}

#[cfg(windows)]
#[test]
fn windows_authenticode_rejects_unsigned_binary() {
    use e4d_render::updater::{extract_file_from_zip, verify_windows_authenticode};

    let exe = std::env::current_exe().unwrap();
    // Test runner binary compiled by Cargo is unsigned and must be rejected.
    assert!(verify_windows_authenticode(&exe, None).is_err());

    // Optional live check against a real Azure-signed release zip (set E4D_TEST_SIGNED_ZIP).
    if let Ok(zip_path) = std::env::var("E4D_TEST_SIGNED_ZIP") {
        let zip_bytes = std::fs::read(&zip_path).expect("reading E4D_TEST_SIGNED_ZIP");
        let bin = extract_file_from_zip(&zip_bytes, "e4d-render.exe", 32 * 1024 * 1024)
            .expect("extracting e4d-render.exe from real release zip");
        let tmp_dir = std::env::temp_dir().join(format!(
            "e4d-signed-verify-{}",
            e4d_render::queue::RenderJob::generate_id()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let _guard = TempDirGuard(tmp_dir.clone());
        let extracted = tmp_dir.join("e4d-render.exe");
        std::fs::write(&extracted, &bin).unwrap();
        verify_windows_authenticode(&extracted, Some(&extracted))
            .expect("real Azure-signed e4d-render.exe must pass WinVerifyTrust and publisher pin");
    }
}

#[test]
fn graphics_profile_loader_season_daylight_and_overrides() {
    use e4d_render::graphics::{
        apply_post_processing_rgb, apply_seasonal_foliage_to_model, apply_seasonal_tile_hsl,
        parse_iso8601_utc_ms, parse_properties_str, resolve_scene_graphics, resolve_season,
        sun_position_rad, utc_month_from_ms, ActiveRenderer, ColorBlindMode, DaylightCycleMode,
        GraphicsConfig, GraphicsMode, PostProcessSettings, ResolvedGraphicsProfile,
        SeasonalHemisphere, SeasonalTheme,
    };

    // 1. ISO-8601 UTC timestamp + seasonal calendar resolution
    let dec_ms = parse_iso8601_utc_ms("2026-12-30T00:09:26.123Z").unwrap();
    assert_eq!(utc_month_from_ms(dec_ms), 12);
    assert_eq!(
        resolve_season(SeasonalTheme::Automatic, SeasonalHemisphere::Northern, dec_ms),
        SeasonalTheme::Winter
    );
    assert_eq!(
        resolve_season(SeasonalTheme::Automatic, SeasonalHemisphere::Southern, dec_ms),
        SeasonalTheme::Summer
    );
    let oct_ms = parse_iso8601_utc_ms("2026-10-15T17:00:00Z").unwrap();
    assert_eq!(
        resolve_season(SeasonalTheme::Automatic, SeasonalHemisphere::Northern, oct_ms),
        SeasonalTheme::Autumn
    );

    // 2. Solar astronomy sanity: NYC noon (17:00 UTC) sun is above horizon; midnight (05:00 UTC) is below
    let (noon_alt, _) = sun_position_rad(oct_ms, 40.7128, -74.0060);
    assert!(noon_alt > 0.3, "expected positive sun altitude at NYC noon, got {}", noon_alt);
    let night_ms = parse_iso8601_utc_ms("2026-10-15T05:00:00Z").unwrap();
    let (night_alt, _) = sun_position_rad(night_ms, 40.7128, -74.0060);
    assert!(night_alt < -0.3, "expected negative sun altitude at NYC midnight, got {}", night_alt);

    // 3. Java .properties parser + synthetic RuneLite profiles2 resolution
    let parsed = parse_properties_str(
        "# comment\nrunelite.hdplugin=true\nhd.seasonalTheme=AUTOMATIC\nhd.daylightCycle=SUNSET\nhd.drawDistance=85\nhd.colorBlindMode=PROTANOPE\n",
    );
    assert_eq!(parsed.get("runelite.hdplugin").map(String::as_str), Some("true"));
    assert_eq!(parsed.get("hd.daylightCycle").map(String::as_str), Some("SUNSET"));

    let tmp_rl = std::env::temp_dir().join(format!(
        "e4d-rl-prof-{}",
        e4d_render::queue::RenderJob::generate_id()
    ));
    let prof_dir = tmp_rl.join("profiles2");
    std::fs::create_dir_all(&prof_dir).unwrap();
    let _guard = TempDirGuard(tmp_rl.clone());
    std::fs::write(
        prof_dir.join("profiles.json"),
        r#"{"profiles":[{"id":42,"name":"Main","active":true}]}"#,
    )
    .unwrap();
    std::fs::write(
        prof_dir.join("Main-42.properties"),
        "runelite.hdplugin=true\nhd.seasonalTheme=AUTOMATIC\nhd.seasonalHemisphere=NORTHERN\nhd.daylightCycle=SUNSET\nhd.drawDistance=80\nhd.fogDepthMode=DYNAMIC\nhd.atmosphericLighting=true\nhd.colorBlindMode=PROTANOPE\n",
    )
    .unwrap();

    let cfg = GraphicsConfig {
        enabled: Some(true),
        mode: GraphicsMode::Auto,
        runelite_dir: Some(tmp_rl.to_string_lossy().to_string()),
        ..GraphicsConfig::default()
    };
    let prof = ResolvedGraphicsProfile::resolve(&cfg, Some(dec_ms));
    assert_eq!(prof.renderer, ActiveRenderer::Hd117);
    assert_eq!(prof.seasonal_theme, SeasonalTheme::Winter);
    assert_eq!(prof.daylight_cycle, DaylightCycleMode::Sunset);
    assert_eq!(prof.draw_distance_tiles as i32, 80);
    // Personal colorblind filter stays off by default for shared clips unless explicitly opted in.
    assert_eq!(prof.colorblind_mode, ColorBlindMode::None);

    // 4. 117 HD area resolution: Lumbridge Overworld gets Winter snow & sky dome; Kharidian Desert stays snowless; TzHaar gets volcanic lighting
    let lumb = resolve_scene_graphics(&prof, 3222, 3218, 0, false, 0, "surface");
    assert!(lumb.is_overworld);
    assert!(lumb.allow_seasonal_snow);
    assert!(lumb.sky_dome.is_some());
    assert!(lumb.lighting.is_some());

    let desert = resolve_scene_graphics(&prof, 3300, 3100, 0, false, 0, "surface");
    assert!(!desert.allow_seasonal_snow, "Kharidian Desert should not get Winter snow");

    let tzhaar = resolve_scene_graphics(&prof, 2445, 5178, 0, false, 0, "tzhaar");
    assert_eq!(tzhaar.env_key, "TZHAAR");
    assert!(!tzhaar.allow_seasonal_snow);

    // 5. Seasonal ground snow & autumn foliage transforms
    let grass_hsl: u16 = (18 << 10) | (5 << 7) | 52;
    let winter_grass = apply_seasonal_tile_hsl(grass_hsl, -1, &lumb);
    assert_ne!(winter_grass, grass_hsl);
    assert!((winter_grass & 0x7F) > 85, "Winter snow should brighten grass");
    assert!(((winter_grass >> 7) & 0x7) <= 1, "Winter snow should desaturate grass");

    let mut autumn_prof = prof.clone();
    autumn_prof.seasonal_theme = SeasonalTheme::Autumn;
    let lumb_autumn = resolve_scene_graphics(&autumn_prof, 3222, 3218, 0, false, 0, "surface");
    let trunk_hsl = ((6u16 << 10) | (4 << 7) | 38) as i16;
    let leaf_hsl = ((20u16 << 10) | (5 << 7) | 48) as i16;
    let mut face_colors = [trunk_hsl, leaf_hsl];
    apply_seasonal_foliage_to_model(&mut face_colors, None, "Oak tree", 2, &lumb_autumn);
    assert_eq!(face_colors[0], trunk_hsl, "Tree trunk should stay brown");
    assert_ne!(face_colors[1], leaf_hsl, "Tree canopy should turn autumn hue");

    // 6. Post-processing colorblind Daltonization modifies red-green contrast safely
    let mut px = [220u8, 40, 40, 40, 200, 40];
    let orig = px;
    apply_post_processing_rgb(
        &mut px,
        2,
        1,
        PostProcessSettings {
            colorblind_mode: ColorBlindMode::Protanope,
            colorblind_intensity: 1.0,
            ..PostProcessSettings::default()
        },
    );
    assert_ne!(px, orig);
}

#[test]
fn service_config_load_strips_utf8_bom() {
    let dir = std::env::temp_dir().join(format!("e4d-bom-test-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("config.json");
    let cfg = ServiceConfig {
        routes: vec![RouteConfig {
            id: "default".into(),
            token_sha256: hash_token_hex("test-token-1234567890"),
            discord_webhook_url:
                "https://discord.com/api/webhooks/123456789012345678/abcdefghijklmnopqrstuvwxyz012345"
                    .into(),
            render: None,
        }],
        ..ServiceConfig::default()
    };
    let mut bytes = vec![0xEF, 0xBB, 0xBF];
    bytes.extend_from_slice(&serde_json::to_vec_pretty(&cfg).unwrap());
    std::fs::write(&path, &bytes).unwrap();

    let loaded = ServiceConfig::load(&path).expect("BOM-prefixed config.json should load cleanly");
    assert_eq!(loaded.worker.render_timeout_secs, 120);
    assert_eq!(loaded.routes.len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}
