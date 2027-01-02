use e4d_render::cache::defs::build_hsl_palette;
use e4d_render::cache::js5::{unpack_group_files, BinReader};
use e4d_render::e4d::lerp_angle_2048;
use e4d_render::raster::{Camera, FrameBuffer, WorldTri};

#[test]
fn bin_reader_short_smart() {
    // <128 -> v - 64; >=128 -> u16 - 0xC000
    let data = [64u8, 0u8, 127u8, 0xC0, 0x00, 0xC0, 0x64, 0xBF, 0x9C];
    let mut r = BinReader::new(&data);
    assert_eq!(r.read_short_smart().unwrap(), 0);
    assert_eq!(r.read_short_smart().unwrap(), -64);
    assert_eq!(r.read_short_smart().unwrap(), 63);
    assert_eq!(r.read_short_smart().unwrap(), 0);
    assert_eq!(r.read_short_smart().unwrap(), 100);
    assert_eq!(r.read_short_smart().unwrap(), -100);
}

#[test]
fn unpack_multi_file_archive() {
    // Two files: [1, 2, 3] and [4, 5], 1 chunk
    let mut buf = vec![1u8, 2, 3, 4, 5];
    buf.extend_from_slice(&3i32.to_be_bytes()); // file 0 size = 3
    buf.extend_from_slice(&(-1i32).to_be_bytes()); // file 1 size = 3 + (-1) = 2
    buf.push(1); // 1 chunk
    let files = unpack_group_files(&buf, &[10, 20]).unwrap();
    assert_eq!(files.get(&10).unwrap(), &vec![1, 2, 3]);
    assert_eq!(files.get(&20).unwrap(), &vec![4, 5]);
}

#[test]
fn osrs_camera_centers_inferno_player() {
    // Real Inferno sample: player at (10722.5, 10667.5), ground y=-240
    // Camera at (10722.724, 10674.08), height=2302.024, yaw=1012.93, pitch=383.0
    let cam = Camera::from_osrs(
        10722.724 * 128.0,
        -2302.024,
        10674.08 * 128.0,
        1012.93,
        383.0,
        389.0,
        960,
        540,
    );
    let view = cam.world_to_view([10722.5 * 128.0, -240.0, 10667.5 * 128.0]);
    assert!(view[0].abs() < 25.0, "expected player near center X, got {}", view[0]);
    assert!(view[1].abs() < 40.0, "expected player near center Y, got {}", view[1]);
    assert!(view[2] > 2000.0 && view[2] < 2400.0, "unexpected depth {}", view[2]);
}

#[test]
fn angle_wrap_shortest_arc() {
    let mid = lerp_angle_2048(2040.0, 8.0, 0.5);
    assert!(mid < 1.0 || mid > 2047.0, "expected ~0, got {}", mid);
}

#[test]
fn hsl_palette_non_black_high_lum() {
    let pal = build_hsl_palette(0.75);
    let whiteish = pal[126];
    assert!(whiteish[0] > 200 && whiteish[1] > 200 && whiteish[2] > 200);
}

#[test]
fn rasterizer_draws_visible_triangle() {
    let cam = Camera::from_osrs(0.0, 0.0, 0.0, 0.0, 0.0, 400.0, 128, 128);
    let mut fb = FrameBuffer::new(128, 128, [0, 0, 0]);
    let tri = WorldTri {
        v0: [-100.0, -100.0, 500.0],
        v1: [100.0, -100.0, 500.0],
        v2: [0.0, 100.0, 500.0],
        c0: [255, 0, 0],
        c1: [0, 255, 0],
        c2: [0, 0, 255],
        alpha: 0,
        tex_id: -1,
        uv0: [0.0, 0.0],
        uv1: [1.0, 0.0],
        uv2: [0.0, 1.0],
    };
    fb.draw_world_tri(&cam, &tri, true, 2000.0, 4000.0);
    let lit_pixels = fb.rgb.as_chunks::<3>().0.iter().filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0).count();
    assert!(lit_pixels > 500, "expected >500 lit pixels, got {}", lit_pixels);
}

#[test]
fn decode_real_osrs_headicons_hitsplats_and_font() {
    use e4d_render::cache::openrs2::OpenRs2Cache;
    use e4d_render::cache::AssetStore;
    use std::path::Path;

    let cache_dir = Path::new(".e4d-cache");
    if !cache_dir.exists() {
        return;
    }
    let raw = OpenRs2Cache::open_for_revision(cache_dir, 242, None).unwrap();
    let assets = AssetStore::new(raw);
    assets.warm_configs().unwrap();

    // Prayer headicons (Index 8, group 440): melee=0, range=1, mage=2, retribution=3, smite=4, redemption=5
    let prayers = assets.sprites(440).expect("HEADICONS_PRAYER group 440");
    assert!(prayers.len() >= 6, "expected >=6 prayer icons, got {}", prayers.len());
    for idx in 0..6 {
        let opaque = prayers[idx].rgba.iter().filter(|p| p[3] > 0).count();
        assert!(opaque > 20, "prayer icon {} had only {} opaque pixels", idx, opaque);
    }

    // Hitsplat defs (Index 2, group 32): 12=BLOCK_ME, 13=BLOCK_OTHER, 16=DAMAGE_ME, 17=DAMAGE_OTHER, 43=MAX_ME
    for id in [0u32, 1, 2, 12, 13, 16, 17, 43, 65] {
        if let Ok(Some(raw_b)) = assets.raw.get_file(2, 32, id) {
            println!("RAW hitsplat {} ({} bytes): {:02X?}", id, raw_b.len(), raw_b);
        }
        if let Some(def) = assets.hitsplat(id) {
            println!(
                "Hitsplat {}: font={} color={:?} left={} left2={} bg={} right={} off_y={} fmt={:?}",
                id,
                def.font_id,
                def.text_color,
                def.left_sprite,
                def.left_sprite2,
                def.background_sprite,
                def.right_sprite,
                def.text_offset_y,
                def.string_format
            );
        }
    }
    let def16 = assets.hitsplat(16).expect("hitsplat 16");
    assert!(
        def16.background_sprite >= 0 || def16.left_sprite >= 0,
        "hitsplat 16 missing sprites"
    );

    // Synthesize real OSRS Index 4 sounds from the Inferno clip
    for sid in [2677u32, 597, 521] {
        let pcm = assets
            .sound_pcm(sid)
            .unwrap_or_else(|| panic!("sound effect {} missing", sid));
        assert!(pcm.len() > 200, "sound {} too short: {}", sid, pcm.len());
        let peak = pcm.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak.is_finite() && peak > 0.005, "sound {} silent/NaN (peak={})", sid, peak);
    }

    // Verify Grim Reaper scythe animation (seq 437) has classic multi-frame lengths
    let seq437 = assets.sequence(437).expect("sequence 437 (Death scythe)");
    assert!(seq437.frame_ids.len() >= 4, "expected multi-frame seq 437, got {}", seq437.frame_ids.len());
}

#[test]
fn sailing_boat_pose_holds_anchored_and_transforms() {
    use e4d_render::e4d::Recording;

    let ndjson = concat!(
        "{\"type\":\"mccr.header\",\"format\":\"mccr/0.1\",\"osrs\":{\"cache_revision\":243},\"place_id\":\"surface\",\"actors\":[{\"id\":\"player\",\"name\":\"Sailor\"}]}\n",
        "{\"type\":\"osrs.boat\",\"elapsed_s\":0.01,\"payload\":{\"boat\":\"boat:1\",\"scope\":\"scene\",\"size_x\":8,\"size_y\":16,\"objects\":[{\"x\":2,\"y\":5,\"plane\":1,\"id\":60507,\"type\":10,\"orientation\":1}]}}\n",
        "{\"type\":\"osrs.boat\",\"elapsed_s\":0.01,\"payload\":{\"boat\":\"boat:1\",\"scope\":\"ground\",\"plane\":1,\"x\":0,\"columns\":8,\"tiles\":[[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[0,0,0,0,0,[12345678,0,0,0],0,0,0,0,0,0,0,0,0,0]],\"heights\":[[-32,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[-32,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[-32,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[-32,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]]}}\n",
        "{\"type\":\"osrs.motion\",\"elapsed_s\":0.02,\"payload\":{\"samples\":[],\"boats\":[[\"boat:1\",1906.0,3839.0,0,1.0,0.0]]}}\n"
    );
    let rec = Recording::load_from_bytes(ndjson.as_bytes(), 1024 * 1024).unwrap();
    let scene = &rec.scenes[0];
    let boat = scene
        .boats
        .get("boat:1")
        .and_then(|v| v.first())
        .expect("parsed boat:1");
    assert_eq!(boat.width, 8);
    assert_eq!(boat.length, 16);
    assert_eq!(boat.deck_plane, 1);
    assert_eq!(boat.looks.len(), 1);
    // Anchored boat must retain its pose long after the single motion event.
    let pl = boat.placement_at(32.0, &scene.terrain).expect("placement at 32s");
    assert!((pl.pose.x - 1906.0).abs() < 1e-6);
    let (wx, wy) = pl.local_to_world(4.0, 8.0);
    assert!((wx - 1906.0).abs() < 1e-6 && (wy - 3839.0).abs() < 1e-6);
}

fn push_leb128_u32(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn zigzag_encode_i32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[test]
fn raw_e4d_v1_binary_container_decodes_frames_and_boats() {
    use e4d_render::e4d::Recording;
    use e4d_render::local_watch::is_complete_e4d_payload;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    let mut raw = Vec::new();
    raw.extend_from_slice(b"E4D\x01");

    // Frame 1 (tag 0): mccr.header JSON
    let hdr = br#"{"type":"mccr.header","format":"mccr/0.1","osrs":{"cache_revision":243},"place_id":"surface","actors":[{"id":"player","name":"BinaryTester"}]}"#;
    raw.push(0);
    push_leb128_u32(&mut raw, hdr.len() as u32);
    raw.extend_from_slice(hdr);

    // Frame 2 (tag 0): osrs.boat scene setup
    let boat_row = br#"{"type":"osrs.boat","elapsed_s":0.05,"payload":{"boat":"boat:7","scope":"scene","size_x":8,"size_y":16,"objects":[]}}"#;
    raw.push(0);
    push_leb128_u32(&mut raw, boat_row.len() as u32);
    raw.extend_from_slice(boat_row);

    // Frame 3 (tag 1): anchor motion frame at elapsed_s=1.0000 defining "player" at (3200.5, 3210.25)
    let mut f3 = Vec::new();
    let tpl = br#"{"type":"osrs.motion","elapsed_s":1.0,"payload":{}}"#;
    push_leb128_u32(&mut f3, tpl.len() as u32);
    f3.extend_from_slice(tpl);
    // Binary motion packet: 1 sample, index=0 (new actor "player"), mask=0x7F (all 7 fields)
    push_leb128_u32(&mut f3, 1);
    push_leb128_u32(&mut f3, 0);
    push_leb128_u32(&mut f3, 6);
    f3.extend_from_slice(b"player");
    f3.push(0x7F);
    for val in [3_200_500i32, 3_210_250, 0, 512, 808, 2, 808] {
        push_leb128_u32(&mut f3, zigzag_encode_i32(val));
    }
    raw.push(1);
    push_leb128_u32(&mut raw, f3.len() as u32);
    raw.extend_from_slice(&f3);

    // Frame 4 (tag 6 = delta 2 | boats 4): +5000 ticks (+0.5s -> t=1.5s), player moves +1.0 tile X, boat pose attached
    let mut f4 = Vec::new();
    push_leb128_u32(&mut f4, 1); // serial_inc
    push_leb128_u32(&mut f4, 5_000); // delta_ticks (0.5s)
    push_leb128_u32(&mut f4, 0); // utc_correction
    let boats_json = br#"[["boat:7",3202.0,3210.0,0,1.0,0.0]]"#;
    push_leb128_u32(&mut f4, boats_json.len() as u32);
    f4.extend_from_slice(boats_json);
    // Binary motion packet: 1 sample, index=1 ("player"), mask=0x01 (dx velocity delta = -3_199_500 -> values[0] = +1000)
    // Wait: actor.x accumulates actor.values[0], so to move x by +1000 (from 3_200_500 to 3_201_500),
    // values[0] must become +1000 -> delta = 1000 - 3_200_500 = -3_199_500, and values[1] must become 0 -> delta = -3_210_250!
    push_leb128_u32(&mut f4, 1);
    push_leb128_u32(&mut f4, 1);
    f4.push(0x03); // fields 0 and 1
    push_leb128_u32(&mut f4, zigzag_encode_i32(1_000 - 3_200_500));
    push_leb128_u32(&mut f4, zigzag_encode_i32(-3_210_250));
    raw.push(6);
    push_leb128_u32(&mut raw, f4.len() as u32);
    raw.extend_from_slice(&f4);

    assert!(is_complete_e4d_payload(&raw));

    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&raw).unwrap();
    let gz = enc.finish().unwrap();
    assert!(is_complete_e4d_payload(&gz));

    let rec = Recording::load_from_bytes(&gz, 1024 * 1024).unwrap();
    assert_eq!(rec.player_name, "BinaryTester");
    assert_eq!(rec.revision, 243);
    assert!((rec.duration - 1.5).abs() < 1e-6);
    let scene = &rec.scenes[0];
    let player = scene.actors.get("player").expect("player actor");
    assert_eq!(player.motion.len(), 2);
    assert!((player.motion[0].x - 3200.5).abs() < 1e-6);
    assert!((player.motion[0].y - 3210.25).abs() < 1e-6);
    assert!((player.motion[1].x - 3201.5).abs() < 1e-6);
    assert!((player.motion[1].y - 3210.25).abs() < 1e-6);
    let boat = scene.boats.get("boat:7").and_then(|v| v.first()).expect("boat:7");
    assert_eq!(boat.poses.len(), 1);
    assert!((boat.poses[0].x - 3202.0).abs() < 1e-6);
}

#[test]
fn parity_events_binary_v1_scenes_boats_gone_graphics_drops_variants_voice_hud() {
    use base64::Engine as _;
    use e4d_render::audio::mix_voice_chunks;
    use e4d_render::e4d::Recording;

    // Encode a 1-actor binary-v1 motion packet for a second player "p:ally" at (3205.0, 3206.0)
    let mut pkt = Vec::new();
    push_leb128_u32(&mut pkt, 1);
    push_leb128_u32(&mut pkt, 0);
    push_leb128_u32(&mut pkt, 6);
    pkt.extend_from_slice(b"p:ally");
    pkt.push(0x7F);
    for val in [3_205_000i32, 3_206_000, 0, 1024, -1, 0, 808] {
        push_leb128_u32(&mut pkt, zigzag_encode_i32(val));
    }
    let pkt_b64 = base64::engine::general_purpose::STANDARD_NO_PAD.encode(&pkt);

    // Encode a 160-sample (10 ms @ 16 kHz) voice sine wave PCM16LE chunk
    let mut pcm_bytes = Vec::with_capacity(320);
    for i in 0..160usize {
        let s = ((i as f64 * 440.0 * std::f64::consts::TAU / 16_000.0).sin() * 12_000.0) as i16;
        pcm_bytes.extend_from_slice(&s.to_le_bytes());
    }
    let pcm_b64 = base64::engine::general_purpose::STANDARD.encode(&pcm_bytes);

    let ndjson = format!(
        concat!(
            "{{\"type\":\"mccr.header\",\"format\":\"mccr/0.1\",\"osrs\":{{\"cache_revision\":243,\"motion_xy\":\"binary-v1\"}},\"place_id\":\"surface\",\"actors\":[{{\"id\":\"player\",\"name\":\"Hero\"}}]}}\n",
            "{{\"type\":\"osrs.appearance\",\"elapsed_s\":0.1,\"user_id\":\"p:ally\",\"payload\":{{\"equipment_ids\":[0,0,0,2048],\"colors\":[1,2,3,4,5],\"female\":true}}}}\n",
            "{{\"type\":\"osrs.motion\",\"elapsed_s\":0.2,\"payload\":{{\"samples\":\"{pkt}\"}}}}\n",
            "{{\"type\":\"osrs.boat\",\"elapsed_s\":0.1,\"payload\":{{\"boat\":\"boat:1\",\"scope\":\"scene\",\"size_x\":8,\"size_y\":16,\"objects\":[]}}}}\n",
            "{{\"type\":\"osrs.motion\",\"elapsed_s\":0.15,\"payload\":{{\"samples\":[],\"boats\":[[\"boat:1\",3200.0,3200.0,0,1.0,0.0]]}}}}\n",
            "{{\"type\":\"osrs.boat\",\"elapsed_s\":2.0,\"payload\":{{\"boat\":\"boat:1\",\"scope\":\"gone\"}}}}\n",
            "{{\"type\":\"osrs.graphics\",\"elapsed_s\":0.5,\"payload\":{{\"spawn\":[[42,199,3204.5,3205.5,0,240,0]],\"ran\":[0.0]}}}}\n",
            "{{\"type\":\"osrs.graphics\",\"elapsed_s\":1.5,\"payload\":{{\"end\":[42]}}}}\n",
            "{{\"type\":\"osrs.ground_items\",\"elapsed_s\":0.6,\"payload\":{{\"scope\":\"spawned\",\"items\":[[3204,3205,0,995,10000]]}}}}\n",
            "{{\"type\":\"osrs.ground_items\",\"elapsed_s\":1.8,\"payload\":{{\"scope\":\"despawned\",\"items\":[[3204,3205,0,995,10000]]}}}}\n",
            "{{\"type\":\"presence\",\"elapsed_s\":0.3,\"user_id\":\"npc:boss\",\"payload\":{{\"npc_id\":100}}}}\n",
            "{{\"type\":\"osrs.npc_variant\",\"elapsed_s\":1.0,\"user_id\":\"npc:boss\",\"payload\":{{\"shown_npc_id\":200}}}}\n",
            "{{\"type\":\"osrs.poses\",\"elapsed_s\":0.4,\"payload\":{{\"poses\":[[\"player\",3200,3200,0,0,0,-1,808,0,199,-1,100]]}}}}\n",
            "{{\"type\":\"osrs.microphone\",\"elapsed_s\":0.5,\"payload\":{{\"start_s\":0.4,\"pcm16le\":\"{pcm}\"}}}}\n",
            "{{\"type\":\"osrs.click\",\"elapsed_s\":0.7,\"payload\":{{\"at\":[400,250],\"canvas\":[800,500],\"kind\":\"attack\",\"target\":\"npc:boss\"}}}}\n",
            "{{\"type\":\"osrs.boss_hp\",\"elapsed_s\":0.8,\"payload\":{{\"shown\":true,\"npc_id\":200,\"hp\":450,\"max\":1000,\"boss\":true}}}}\n",
            "{{\"type\":\"osrs.chatbox\",\"elapsed_s\":0.9,\"payload\":{{\"kind\":\"game\",\"text\":\"Welcome to Old School RuneScape.\"}}}}\n",
            "{{\"type\":\"osrs.widgets\",\"elapsed_s\":0.01,\"payload\":{{\"group\":149,\"whole\":true,\"parent\":10747980,\"c\":[{{\"k\":0,\"type\":0,\"at\":[0,0,190,261]}},{{\"k\":0,\"d\":0,\"type\":5,\"parent\":0,\"at\":[16,8,36,32],\"item\":[27281,1,2],\"flip\":[1,0]}}]}}}}\n",
            "{{\"type\":\"mccr.scene\",\"elapsed_s\":3.0,\"payload\":{{\"dimension\":\"osrs:instance\"}}}}\n",
            "{{\"type\":\"osrs.region\",\"elapsed_s\":3.0,\"payload\":{{\"base_x\":5000,\"base_y\":5000,\"instance\":true}}}}\n"
        ),
        pkt = pkt_b64,
        pcm = pcm_b64
    );

    let rec = Recording::load_from_bytes(ndjson.as_bytes(), 2 * 1024 * 1024).unwrap();
    assert_eq!(rec.scenes.len(), 2);
    assert_eq!(rec.scene_index_at(1.0), 0);
    assert_eq!(rec.scene_index_at(3.5), 1);
    assert!(rec.scenes[1].instance);

    let s0 = &rec.scenes[0];
    // Other player appearance + binary-v1 motion
    assert!(rec.appearance_at("p:ally", 0.5).unwrap().female);
    let ally = s0.actors.get("p:ally").expect("ally actor");
    assert!((ally.motion[0].x - 3205.0).abs() < 1e-6);

    // Boat despawned at t=2.0 via scope:"gone"
    let boat = &s0.boats.get("boat:1").unwrap()[0];
    assert!(boat.placement_at(1.0, &s0.terrain).is_some());
    assert!(boat.placement_at(2.5, &s0.terrain).is_none());

    // Ground graphic spawn & end
    assert_eq!(s0.graphics.len(), 1);
    assert_eq!(s0.graphics[0].id, 199);
    assert!((s0.graphics[0].end_t - 1.5).abs() < 1e-6);

    // Ground item spawn & despawn
    assert_eq!(s0.ground_items.len(), 1);
    assert_eq!(s0.ground_items[0].item_id, 995);
    assert!((s0.ground_items[0].end_t - 1.8).abs() < 1e-6);

    // Dynamic NPC variant switch
    let boss = s0.actors.get("npc:boss").unwrap();
    let dummy = e4d_render::e4d::ActorSample {
        t: 0.5,
        anim_t: 0.5,
        pose_t: 0.5,
        x: 0.0,
        y: 0.0,
        plane: 0,
        orientation: 0,
        animation: -1,
        frame: 0,
        pose_animation: -1,
        npc_id: 100,
    };
    assert_eq!(boss.effective_npc_id(&dummy, 0.5), 100);
    assert_eq!(boss.effective_npc_id(&dummy, 1.2), 200);

    // Actor-attached graphic
    let player = s0.actors.get("player").unwrap();
    let ag = player.active_graphic(0.5).expect("player active graphic");
    assert_eq!(ag.id, 199);
    assert_eq!(ag.height, 100);

    // Click, Boss HP, Chatbox, Widget full-name fields
    assert_eq!(rec.clicks.len(), 1);
    assert!(rec.clicks[0].is_action);
    assert!((rec.clicks[0].norm_x - 0.5).abs() < 1e-5);
    assert_eq!(rec.boss_hp.len(), 1);
    assert_eq!(rec.boss_hp[0].hp, 450);
    assert_eq!(rec.chatbox.len(), 1);
    assert_eq!(rec.widget_events.len(), 1);
    match &rec.widget_events[0] {
        e4d_render::e4d::WidgetEvent::GroupUpdate { group, comps, .. } => {
            assert_eq!(*group, 149);
            assert_eq!(comps.len(), 2);
            assert_eq!(comps[1].comp_type, Some(5));
            assert_eq!(comps[1].parent, Some(0));
            assert_eq!(comps[1].item, Some((27281, 1, 2)));
            assert_eq!(comps[1].flip, Some(1));
        }
        other => panic!("expected GroupUpdate, got {:?}", other),
    }

    // Voice chunk decoding & 16 kHz -> 22.05 kHz resampling
    assert_eq!(rec.voice_chunks.len(), 1);
    assert_eq!(rec.voice_chunks[0].pcm.len(), 160);
    let mut mix = vec![0.0f32; 22_050]; // 1.0s buffer
    assert!(mix_voice_chunks(&rec.voice_chunks, 0.0, 1.0, 0.1, 22_050, &mut mix));
    // First 0.45s (before start_s 0.4 + lead 0.1 = 0.5s) must be silent
    assert!(mix[..9_000].iter().all(|&v| v == 0.0));
    // Around 0.505s (sample ~11,135) must contain resampled sine wave energy
    let peak = mix[11_025..11_250].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(peak > 0.2, "expected resampled voice signal peak > 0.2, got {}", peak);
}

#[test]
fn bridge_tile_heights_stay_flat_across_all_four_corners() {
    use e4d_render::e4d::TerrainData;

    let mut terrain = TerrainData::default();
    terrain.bridges.insert((10, 20));
    // Physical plane 0 = river water at height 0; physical plane 1 = bridge deck at height -240.
    for x in 10..=11 {
        for y in 20..=21 {
            terrain.heights.insert((x, y, 0), 0);
            terrain.heights.insert((x, y, 1), -240);
        }
    }
    // Even near the edge of the bridge bordering non-bridge tile (11, 20), all 4 corners
    // of tile (10, 20) must sample physical plane 1 so the bridge deck never slants down to 0.
    let h_edge = terrain.surface_height(10.95, 20.5, 0);
    assert!(
        (h_edge - (-240.0)).abs() < 1e-4,
        "bridge edge slanted unexpectedly: {}",
        h_edge
    );
    // Physical plane 0 underneath remains at water elevation 0.0
    assert!((terrain.physical_surface_height(10.5, 20.5, 0) - 0.0).abs() < 1e-4);
}

#[test]
fn maya_skeletal_skinning_transforms_vertices() {
    use e4d_render::cache::defs::FramemapDef;
    use e4d_render::cache::maya::{Mat4, MayaAnimDef, MayaBone, MayaCurve, MayaSkeleton};
    use e4d_render::cache::model::ModelData;
    use std::sync::Arc;

    let bone = MayaBone {
        parent_id: -1,
        local_bind: vec![Mat4::identity()],
        global_bind: vec![Mat4::identity()],
        inv_global_bind: vec![Mat4::identity()],
        rest_rotations: vec![[0.0, 0.0, 0.0]],
        rest_translations: vec![[0.0, 0.0, 0.0]],
        rest_scales: vec![[1.0, 1.0, 1.0]],
    };
    let fm = Arc::new(FramemapDef {
        id: 1,
        types: Vec::new(),
        frame_maps: Vec::new(),
        animaya_skeleton: Some(MayaSkeleton {
            num_matrices: 1,
            bones: vec![bone],
        }),
    });

    // Constant translation curves: tx=+100, ty=-50, tz=+25
    let const_curve = |v: f32| MayaCurve {
        min_t: 0,
        max_t: 10,
        before_val: v,
        after_val: v,
        samples: vec![v; 11],
    };
    let mut channels: [Option<MayaCurve>; 9] = std::array::from_fn(|_| None);
    channels[3] = Some(const_curve(100.0));
    channels[4] = Some(const_curve(-50.0));
    channels[5] = Some(const_curve(25.0));

    let anim = MayaAnimDef {
        id: 1,
        version: 1,
        skeleton_id: 1,
        transform_index: 0,
        framemap: fm,
        bone_curves: vec![channels],
    };

    let mut md = ModelData {
        vx: vec![10],
        vy: vec![20],
        vz: vec![30],
        animaya_groups: Some(vec![vec![0]]),
        animaya_scales: Some(vec![vec![255]]),
        ..Default::default()
    };
    md.apply_maya_frame(&anim, 5);
    // Maya skeletal space negates Y and Z: (10, -20, -30) + (100, -50, 25) = (110, -70, -5) -> (110, 70, 5)
    assert_eq!((md.vx[0], md.vy[0], md.vz[0]), (110, 70, 5));
}

#[test]
fn classic_frame_face_alpha_and_bind_pose_lighting() {
    use e4d_render::cache::defs::{build_hsl_palette, FrameDef, FramemapDef};
    use e4d_render::cache::model::ModelData;
    use std::sync::Arc;

    let pal = build_hsl_palette(0.75);
    // Two triangles in separate vertex/face skin groups (group 0 and group 1)
    let md = ModelData {
        id: 1,
        vx: vec![0, 20, 0, 0, 20, 0],
        vy: vec![0, 0, 0, -10, -10, -10],
        vz: vec![0, 0, 20, 0, 0, 20],
        f1: vec![0, 3],
        f2: vec![1, 4],
        f3: vec![2, 5],
        face_colors: vec![11222, 11222],
        face_transparencies: Some(vec![64, 142]),
        packed_vertex_groups: Some(vec![0, 0, 0, 1, 1, 1]),
        packed_face_groups: Some(vec![0, 1]),
        ..Default::default()
    };

    // Frame: hide group 0 via tt=5 (+28*8 => 255), fade group 1 to exact 254 (+14*8 => 142+112=254),
    // and shrink group 1 to 1/128 via tt=3 (would corrupt normals if lit after animation).
    let framemap = Arc::new(FramemapDef {
        id: 1,
        types: vec![0, 3, 5, 5],
        frame_maps: vec![vec![1], vec![1], vec![0], vec![1]],
        animaya_skeleton: None,
    });
    let frame = FrameDef {
        id: 1,
        framemap,
        index_frame_ids: vec![0, 1, 2, 3],
        tx: vec![0, 1, 28, 14],
        ty: vec![0, 1, 0, 0],
        tz: vec![0, 1, 0, 0],
    };

    let base_lit = md.light(64, 850, -30, -50, -30, &pal, |_| 0);
    let anim_lit = md.light_animated(
        64,
        850,
        -30,
        -50,
        -30,
        &pal,
        |_| 0,
        Some(&frame),
        None,
        (128, 128, 128),
        0,
    );

    // Group 0 face (alpha 64 + 224 -> 255) must be dropped; only group 1 face remains.
    assert_eq!(anim_lit.faces.len(), 1);
    let f = anim_lit.faces[0];
    // Animated alpha == 254 must NOT be converted into a static -2 black shadow (alpha 128, palette[128]).
    assert_eq!(f.alpha, 254);
    assert_eq!(f.c1, base_lit.faces[1].c1);
    assert_eq!(f.c2, base_lit.faces[1].c2);
    assert_eq!(f.c3, base_lit.faces[1].c3);
}

#[test]
fn spotanim_fireworks_411_hides_finished_bursts() {
    use e4d_render::cache::defs::build_hsl_palette;
    use e4d_render::cache::openrs2::OpenRs2Cache;
    use e4d_render::cache::AssetStore;

    let cache_dir = std::path::Path::new(".e4d-cache");
    if !cache_dir.exists() {
        return;
    }
    let Ok(raw) = OpenRs2Cache::open_for_revision(cache_dir, 243, None) else {
        return;
    };
    let assets = AssetStore::new(raw);
    if assets.warm_configs().is_err() {
        return;
    }
    let Some(sa) = assets.spotanim(199) else {
        return;
    };
    let md = assets.model(sa.model_id as u32).expect("model 411");
    let fg = md
        .packed_face_groups
        .as_ref()
        .expect("model 411 must decode packed_face_groups");
    assert_eq!(fg.len(), 1120);
    for g in 0..4u8 {
        assert_eq!(fg.iter().filter(|&&x| x == g).count(), 280);
    }

    let seq = assets.sequence(sa.animation_id as u32).expect("seq 913");
    let fr12 = assets.frame(seq.frame_ids[12]).expect("frame 12");
    let pal = build_hsl_palette(0.75);
    let lit = md.light_animated(
        sa.ambient + 64,
        sa.contrast + 850,
        -30,
        -50,
        -30,
        &pal,
        |_| 0,
        Some(&fr12),
        None,
        (sa.resize_x, sa.resize_y, sa.resize_x),
        sa.rotation / 90,
    );
    // At frame 12, burst 0 (group 0) has tt=5 (+28*8 => 255) so all 280 of its faces are hidden;
    // the remaining 3 bursts have 240 visible faces each (the 40 base-208 faces cross 255 after global +8*8).
    assert!(
        lit.faces.len() <= 840,
        "expected finished burst 0 to be hidden at frame 12, got {} faces",
        lit.faces.len()
    );
    assert!(
        lit.faces.len() >= 200,
        "expected active burst 1 to remain visible at frame 12, got {} faces",
        lit.faces.len()
    );
}

#[test]
fn js5_decompression_and_archive_bounds_reject_malformed_bombs() {
    use e4d_render::cache::defs::decode_sprites;
    use e4d_render::cache::js5::{decompress_js5_container, unpack_group_files, ReferenceTable};

    // 1. Forged JS5 gzip header declaring 0xFFFF_FFFF uncompressed bytes must fail cleanly without OOM.
    let mut forged_gzip = Vec::new();
    forged_gzip.push(2); // gzip
    forged_gzip.extend_from_slice(&4u32.to_be_bytes()); // comp_len = 4
    forged_gzip.extend_from_slice(&0xFFFF_FFFFu32.to_be_bytes()); // huge declared uncomp_len
    forged_gzip.extend_from_slice(&[0u8; 4]);
    assert!(decompress_js5_container(&forged_gzip).is_err());

    // 2. Forged ReferenceTable with protocol=7 big-smart group_count = 0x7FFF_FFFF must fail cleanly.
    let forged_ref = [
        7u8, // protocol 7
        0, 0, 0, 1, // revision
        0, // flags
        0xFF, 0xFF, 0xFF, 0xFF, // big_smart = 0x7FFF_FFFF
    ];
    assert!(ReferenceTable::parse(&forged_ref).is_err());

    // 3. Forged multi-file archive footer claiming huge chunk size inside tiny payload must fail cleanly.
    let mut forged_archive = Vec::new();
    forged_archive.extend_from_slice(&0x7FFF_0000i32.to_be_bytes()); // file 0 chunk 0 delta
    forged_archive.extend_from_slice(&0i32.to_be_bytes()); // file 1 chunk 0 delta
    forged_archive.push(1); // 1 chunk
    assert!(unpack_group_files(&forged_archive, &[0, 1]).is_err());

    // 4. Forged sprite header declaring 65535x65535 dimensions inside tiny buffer must fail cleanly.
    let mut forged_sprite = Vec::new();
    forged_sprite.push(0); // flags byte
    forged_sprite.extend_from_slice(&65535u16.to_be_bytes()); // max_w
    forged_sprite.extend_from_slice(&65535u16.to_be_bytes()); // max_h
    forged_sprite.push(0); // palette_len - 1 = 0
    forged_sprite.extend_from_slice(&0u16.to_be_bytes()); // off_x
    forged_sprite.extend_from_slice(&0u16.to_be_bytes()); // off_y
    forged_sprite.extend_from_slice(&65535u16.to_be_bytes()); // width
    forged_sprite.extend_from_slice(&65535u16.to_be_bytes()); // height
    forged_sprite.extend_from_slice(&1u16.to_be_bytes()); // sprite_count = 1
    assert!(decode_sprites(&forged_sprite).is_err());
}

#[test]
fn e4d_parser_clamps_extreme_timestamps_and_rejects_bad_binary_lengths() {
    use e4d_render::e4d::Recording;

    // Absurd elapsed_s in JSONL must not produce an infinite or multi-year recording duration.
    let jsonl = concat!(
        r#"{"type":"mccr.header","elapsed_s":0.0,"osrs":{"cache_revision":243}}"#,
        "\n",
        r#"{"type":"osrs.environment","elapsed_s":1e15,"payload":{"sky_color":123456}}"#,
        "\n"
    );
    let rec = Recording::load_from_bytes(jsonl.as_bytes(), 1024 * 1024).unwrap();
    assert!(rec.duration.is_finite() && rec.duration <= 86_400.0);

    // Truncated E4D v1 anchor template length must fail cleanly.
    let mut bad_bin = b"E4D\x01".to_vec();
    // Header frame (tag=0)
    let hdr = br#"{"type":"mccr.header","elapsed_s":0.0}"#;
    bad_bin.push(0);
    bad_bin.push(hdr.len() as u8);
    bad_bin.extend_from_slice(hdr);
    // Anchor frame (tag=1) whose inner template length exceeds body size
    bad_bin.push(1);
    bad_bin.push(2); // body len = 2
    bad_bin.push(50); // tpl_len = 50 > 2
    bad_bin.push(0);
    assert!(Recording::load_from_bytes(&bad_bin, 1024 * 1024).is_err());
}
