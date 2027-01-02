use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use crate::cache::defs::{OsrsFont, SpriteFrame};
use crate::cache::model::trig_tables;
use crate::cache::AssetStore;
use crate::e4d::{Recording, TileEntry, WidgetCompPatch, WidgetEvent};
use crate::raster::{Camera, FrameBuffer, WorldTri};

#[derive(Debug, Clone)]
pub struct WidgetComp {
    pub k: u32,
    pub d: Option<u32>,
    pub comp_type: u8,
    pub parent: Option<i32>,
    pub hidden: bool,
    pub at: [i32; 4],
    pub sprite: i32,
    pub tile: bool,
    pub flip: u8,
    /// OSRS opacity: 0 = fully opaque, 255 = fully transparent.
    pub alpha: u8,
    pub color: i32,
    pub filled: bool,
    pub text: String,
    pub font: i32,
    pub align: [u8; 3],
    pub shadow: bool,
    pub item: Option<(u32, i32, u8)>,
    pub scroll: [i32; 2],
}

impl Default for WidgetComp {
    fn default() -> Self {
        Self {
            k: 0,
            d: None,
            comp_type: 0,
            parent: None,
            hidden: false,
            at: [0, 0, 0, 0],
            sprite: -1,
            tile: false,
            flip: 0,
            alpha: 0,
            color: 0,
            filled: false,
            text: String::new(),
            font: 494,
            align: [0, 0, 0],
            shadow: false,
            item: None,
            scroll: [0, 0],
        }
    }
}

impl WidgetComp {
    fn apply_patch(&mut self, p: &WidgetCompPatch) {
        if let Some(v) = p.comp_type {
            self.comp_type = v;
        }
        if let Some(v) = p.parent {
            self.parent = Some(v);
        }
        if let Some(v) = p.hidden {
            self.hidden = v;
        }
        if let Some(v) = p.at {
            self.at = v;
        }
        if let Some(v) = p.sprite {
            self.sprite = v;
        }
        if let Some(v) = p.tile {
            self.tile = v;
        }
        if let Some(v) = p.flip {
            self.flip = v;
        }
        if let Some(v) = p.alpha {
            self.alpha = v;
        }
        if let Some(v) = p.color {
            self.color = v;
        }
        if let Some(v) = p.filled {
            self.filled = v;
        }
        if let Some(ref v) = p.text {
            self.text = v.clone();
        }
        if let Some(v) = p.font {
            self.font = v;
        }
        if let Some(v) = p.align {
            self.align = v;
        }
        if let Some(v) = p.shadow {
            self.shadow = v;
        }
        if let Some(v) = p.item {
            self.item = Some(v);
        }
        if let Some(v) = p.scroll {
            self.scroll = v;
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct WidgetGroupState {
    pub group: u32,
    pub parent: Option<i32>,
    pub withheld: bool,
    pub comps: Vec<WidgetComp>,
    pub index: HashMap<(u32, Option<u32>), usize>,
}

impl WidgetGroupState {
    fn rebuild_index(&mut self) {
        self.index.clear();
        for (i, c) in self.comps.iter().enumerate() {
            self.index.insert((c.k, c.d), i);
        }
    }
}

#[derive(Debug, Clone)]
pub struct HudState {
    pub canvas_w: i32,
    pub canvas_h: i32,
    pub resizable: bool,
    pub groups: HashMap<u32, WidgetGroupState>,
}

impl Default for HudState {
    fn default() -> Self {
        Self {
            canvas_w: 790,
            canvas_h: 594,
            resizable: true,
            groups: HashMap::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct Rect {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

impl Rect {
    fn intersect(self, other: Rect) -> Rect {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = (self.x + self.w).min(other.x + other.w);
        let y1 = (self.y + self.h).min(other.y + other.h);
        Rect {
            x: x0,
            y: y0,
            w: (x1 - x0).max(0),
            h: (y1 - y0).max(0),
        }
    }
}

type ItemIconCache = Mutex<HashMap<(u32, u8), Option<Arc<SpriteFrame>>>>;

/// Compact pre-baked minimap tile-color grid for a single `(scene, logical_plane)`.
/// Eliminates ~35,000 HashMap lookups per frame during `draw_minimap_circle`.
struct MinimapPlaneGrid {
    min_x: i32,
    min_y: i32,
    width: usize,
    height: usize,
    colors: Vec<[u8; 3]>,
}

impl MinimapPlaneGrid {
    #[inline]
    fn get(&self, tx: i32, ty: i32) -> [u8; 3] {
        let ox = tx - self.min_x;
        let oy = ty - self.min_y;
        if ox >= 0 && oy >= 0 && (ox as usize) < self.width && (oy as usize) < self.height {
            self.colors[(oy as usize) * self.width + (ox as usize)]
        } else {
            [18, 16, 18]
        }
    }
}

fn build_minimap_grids(rec: &Recording, palette: &[[u8; 3]]) -> Vec<Option<[MinimapPlaneGrid; 4]>> {
    rec.scenes
        .iter()
        .map(|scene| {
            if scene.terrain.tiles.is_empty() {
                return None;
            }
            let mut min_x = i32::MAX;
            let mut max_x = i32::MIN;
            let mut min_y = i32::MAX;
            let mut max_y = i32::MIN;
            for &(tx, ty, _) in scene.terrain.tiles.keys() {
                min_x = min_x.min(tx);
                max_x = max_x.max(tx);
                min_y = min_y.min(ty);
                max_y = max_y.max(ty);
            }
            let width = (max_x as i64 - min_x as i64 + 1) as usize;
            let height = (max_y as i64 - min_y as i64 + 1) as usize;
            if width == 0 || height == 0 || width > 512 || height > 512 {
                return None;
            }
            let grids: [MinimapPlaneGrid; 4] = std::array::from_fn(|p| {
                let pplane = p as i32;
                let mut colors = vec![[18, 16, 18]; width * height];
                for oy in 0..height {
                    let ty = min_y + oy as i32;
                    let row = oy * width;
                    for ox in 0..width {
                        let tx = min_x + ox as i32;
                        let phys = scene.terrain.tile_plane(tx, ty, pplane);
                        let tile = scene
                            .terrain
                            .tiles
                            .get(&(tx, ty, phys))
                            .or_else(|| scene.terrain.tiles.get(&(tx, ty, pplane)));
                        let col = match tile {
                            Some(TileEntry::Paint { sw, .. }) if *sw != 12345678 => {
                                palette[(*sw as usize) & 0xFFFF]
                            }
                            Some(TileEntry::Shaped { faces, .. }) => faces
                                .first()
                                .filter(|f| f.0 != 12345678)
                                .map(|f| palette[(f.0 as usize) & 0xFFFF])
                                .unwrap_or([22, 20, 22]),
                            _ => [18, 16, 18],
                        };
                        colors[row + ox] = col;
                    }
                }
                MinimapPlaneGrid {
                    min_x,
                    min_y,
                    width,
                    height,
                    colors,
                }
            });
            Some(grids)
        })
        .collect()
}

#[derive(Debug, Clone)]
struct CompKeyframe {
    t: f64,
    present: bool,
    hidden: bool,
    comp_type: u8,
    at: [i32; 4],
    alpha: u8,
    text: String,
    sprite: i32,
    item: Option<(u32, i32, u8)>,
    comp: Option<WidgetComp>,
}

impl CompKeyframe {
    fn same_identity(&self, other: &Self) -> bool {
        self.comp_type == other.comp_type
            && self.sprite == other.sprite
            && self.item == other.item
            && self.text == other.text
    }
}

/// Time-indexed OSRS widget HUD snapshots + per-component motion tracks & cached 3D item icons.
pub struct HudRenderer {
    snapshots: Vec<(f64, HudState)>,
    /// Per-component `(group, k, d)` keyframe tracks (only for components with >= 2 events)
    /// so tick-sampled widgets like Group 122 XP drops animate smoothly at 30+ fps.
    comp_tracks: HashMap<(u32, u32, Option<u32>), Vec<CompKeyframe>>,
    /// Dynamic child indices `d` ever observed under Group 122 container `k` (for entry-glide lookup).
    xp_dynamic_children: HashMap<u32, Vec<u32>>,
    /// Pre-baked per-scene minimap tile colors (`[scene_idx][logical_plane]`).
    minimap_grids: Vec<Option<[MinimapPlaneGrid; 4]>>,
    item_icons: ItemIconCache,
}

impl HudRenderer {
    pub fn build(rec: &Recording, palette: &[[u8; 3]]) -> Self {
        let mut snapshots: Vec<(f64, HudState)> = Vec::new();
        let mut comp_tracks: HashMap<(u32, u32, Option<u32>), Vec<CompKeyframe>> = HashMap::new();
        let mut xp_dynamic_children: HashMap<u32, Vec<u32>> = HashMap::new();
        if rec.widget_events.is_empty() {
            return Self {
                snapshots,
                comp_tracks,
                xp_dynamic_children,
                minimap_grids: Vec::new(),
                item_icons: Mutex::new(HashMap::new()),
            };
        }

        let minimap_grids = build_minimap_grids(rec, palette);

        let mut cur = HudState::default();
        let mut i = 0usize;
        while i < rec.widget_events.len() {
            let t = event_time(&rec.widget_events[i]);
            // Batch all widget updates sharing essentially the same timestamp (<= 2ms) into one snapshot.
            while i < rec.widget_events.len() && (event_time(&rec.widget_events[i]) - t).abs() <= 0.002
            {
                let ev = &rec.widget_events[i];
                apply_widget_event(&mut cur, ev);
                record_widget_keyframes(t, &cur, ev, &mut comp_tracks);
                i += 1;
            }
            snapshots.push((t, cur.clone()));
        }

        // Only retain tracks for components that actually changed across >= 2 timestamps.
        comp_tracks.retain(|_, v| v.len() >= 2);
        for &(g, k, d_opt) in comp_tracks.keys() {
            if g == 122 {
                if let Some(d) = d_opt {
                    let list = xp_dynamic_children.entry(k).or_default();
                    if !list.contains(&d) {
                        list.push(d);
                    }
                }
            }
        }
        for list in xp_dynamic_children.values_mut() {
            list.sort_unstable();
        }

        Self {
            snapshots,
            comp_tracks,
            xp_dynamic_children,
            minimap_grids,
            item_icons: Mutex::new(HashMap::new()),
        }
    }

    pub fn empty() -> Self {
        Self {
            snapshots: Vec::new(),
            comp_tracks: HashMap::new(),
            xp_dynamic_children: HashMap::new(),
            minimap_grids: Vec::new(),
            item_icons: Mutex::new(HashMap::new()),
        }
    }

    pub fn has_widgets(&self) -> bool {
        !self.snapshots.is_empty()
    }

    /// Prefetch all Index 8 sprites, Index 8/13 fonts, and Index 7 inventory item models used by widgets
    /// as well as fonts used by boss HP / chatbox overlays.
    pub fn prefetch_all(rec: &Recording, assets: &AssetStore) {
        if rec.widget_events.is_empty() && rec.boss_hp.is_empty() && rec.chatbox.is_empty() {
            return;
        }
        let mut sprites: HashSet<u32> = HashSet::new();
        let mut fonts: HashSet<u32> = HashSet::new();
        let mut item_ids: HashSet<u32> = HashSet::new();
        sprites.insert(169); // COMPASS rose drawn inside RESIZE_COMPASS_MASK (1179) / FIXED_COMPASS_MASK (1184)
        sprites.insert(494);
        sprites.insert(495);
        fonts.insert(494);
        fonts.insert(495);

        for ev in &rec.widget_events {
            if let WidgetEvent::GroupUpdate { comps, .. } = ev {
                for p in comps {
                    if let Some(s) = p.sprite {
                        if s >= 0 {
                            sprites.insert(s as u32);
                        }
                    }
                    if let Some(f) = p.font {
                        if f >= 0 {
                            sprites.insert(f as u32);
                            fonts.insert(f as u32);
                        }
                    }
                    if let Some((iid, _, _)) = p.item {
                        item_ids.insert(iid);
                    }
                }
            }
        }

        let mut model_ids: HashSet<u32> = HashSet::new();
        for iid in item_ids {
            if let Some(item) = assets.item(iid) {
                if item.inventory_model >= 0 {
                    model_ids.insert(item.inventory_model as u32);
                }
            }
        }

        let mut batch: Vec<(u8, u32)> =
            Vec::with_capacity(sprites.len() + fonts.len() + model_ids.len());
        for s in sprites {
            batch.push((8, s));
        }
        for f in fonts {
            batch.push((13, f));
        }
        for m in model_ids {
            batch.push((7, m));
        }
        assets.raw.prefetch_groups(&batch);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_at(
        &self,
        fb: &mut FrameBuffer,
        rec: &Recording,
        assets: &AssetStore,
        palette: &[[u8; 3]],
        actor_positions: &HashMap<&str, [f32; 3]>,
        cam_yaw_2048: f32,
        t: f64,
    ) {
        if self.snapshots.is_empty() {
            return;
        }
        let idx = self.snapshots.partition_point(|(st, _)| *st <= t);
        let state = if idx == 0 {
            &self.snapshots[0].1
        } else {
            &self.snapshots[idx - 1].1
        };

        // Find root viewport group (164 Resizable Classic, 161 Resizable Modern, 548 Fixed, or parent == -1)
        let root_id = state
            .groups
            .values()
            .find(|g| g.parent == Some(-1))
            .map(|g| g.group)
            .or_else(|| {
                [164u32, 161, 548]
                    .into_iter()
                    .find(|id| state.groups.contains_key(id))
            });
        let Some(root_group_id) = root_id else {
            return;
        };

        let vw = fb.width as i32;
        let vh = fb.height as i32;
        let cw = state.canvas_w.max(1);
        let ch = state.canvas_h.max(1);

        // Uniform HUD scale so tall panels fit cleanly on 960x540 while anchoring to screen edges.
        let scale = (vh as f32 / ch as f32).min(vw as f32 / cw as f32).min(1.0);

        // Map `(parent_group, parent_k) -> Vec<child_group_id>` for mounted sub-interfaces.
        let mut mounted: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for g in state.groups.values() {
            if g.withheld {
                continue;
            }
            if let Some(p) = g.parent {
                if p >= 0 {
                    let pg = ((p as u32) >> 16) & 0xFFFF;
                    let pk = (p as u32) & 0xFFFF;
                    mounted.entry((pg, pk)).or_default().push(g.group);
                }
            }
        }
        for list in mounted.values_mut() {
            list.sort_unstable();
        }

        let screen_rect = Rect {
            x: 0,
            y: 0,
            w: vw,
            h: vh,
        };
        let mut ctx = DrawCtx {
            fb,
            rec,
            assets,
            palette,
            actor_positions,
            cam_yaw_2048,
            t,
            state,
            comp_tracks: &self.comp_tracks,
            xp_dynamic_children: &self.xp_dynamic_children,
            minimap_grids: &self.minimap_grids,
            mounted: &mounted,
            scale,
            item_icons: &self.item_icons,
        };

        draw_group(
            &mut ctx,
            root_group_id,
            screen_rect,
            (cw, ch),
            screen_rect,
            0,
        );
    }

    /// Render supplementary 3D-Recorder HUD overlays:
    /// - `osrs.boss_hp` top-center boss health bar
    /// - `osrs.chatbox` recent chat lines (only when widget group 162 is not already visible)
    /// - `osrs.click` expanding yellow walk / red action click crosses
    pub fn render_extra_overlays(
        &self,
        fb: &mut FrameBuffer,
        rec: &Recording,
        assets: &AssetStore,
        t: f64,
    ) {
        if !rec.boss_hp.is_empty() {
            render_boss_hp_bar(fb, rec, assets, t);
        }
        if !rec.chatbox.is_empty() && !self.has_visible_chatbox_widget(t) {
            render_chatbox_overlay(fb, rec, assets, t, !self.has_widgets());
        }
        if !rec.clicks.is_empty() {
            render_click_indicators(fb, rec, t);
        }
    }

    fn has_visible_chatbox_widget(&self, t: f64) -> bool {
        if self.snapshots.is_empty() {
            return false;
        }
        let idx = self.snapshots.partition_point(|(st, _)| *st <= t);
        let state = if idx == 0 {
            &self.snapshots[0].1
        } else {
            &self.snapshots[idx - 1].1
        };
        state
            .groups
            .get(&162)
            .map(|g| !g.withheld && !g.comps.is_empty())
            .unwrap_or(false)
    }
}

struct DrawCtx<'a> {
    fb: &'a mut FrameBuffer,
    rec: &'a Recording,
    assets: &'a AssetStore,
    palette: &'a [[u8; 3]],
    actor_positions: &'a HashMap<&'a str, [f32; 3]>,
    cam_yaw_2048: f32,
    t: f64,
    state: &'a HudState,
    comp_tracks: &'a HashMap<(u32, u32, Option<u32>), Vec<CompKeyframe>>,
    xp_dynamic_children: &'a HashMap<u32, Vec<u32>>,
    minimap_grids: &'a [Option<[MinimapPlaneGrid; 4]>],
    mounted: &'a HashMap<(u32, u32), Vec<u32>>,
    scale: f32,
    item_icons: &'a ItemIconCache,
}

/// Resolve smoothly interpolated floating-point `(at, alpha)` for a visible widget component,
/// or synthesize a smooth entry-glide `WidgetComp` for Group 122 XP drops on their spawn tick.
fn resolve_smooth_comp<'a>(
    tracks: &'a HashMap<(u32, u32, Option<u32>), Vec<CompKeyframe>>,
    group_id: u32,
    k: u32,
    d: Option<u32>,
    cur_comp: Option<&'a WidgetComp>,
    parent_orig_h: i32,
    t: f64,
) -> Option<(Cow<'a, WidgetComp>, [f32; 4], u8)> {
    let cur_visible = cur_comp.map(|c| !c.hidden).unwrap_or(false);
    let Some(kfs) = tracks.get(&(group_id, k, d)) else {
        let c = cur_comp.filter(|c| !c.hidden)?;
        return Some((
            Cow::Borrowed(c),
            [c.at[0] as f32, c.at[1] as f32, c.at[2] as f32, c.at[3] as f32],
            c.alpha,
        ));
    };

    let next_idx = kfs.partition_point(|kf| kf.t <= t);
    let prev_kf = next_idx.checked_sub(1).and_then(|i| kfs.get(i));
    let next_kf = kfs.get(next_idx);

    // Case A: Component is currently hidden/absent, check for Group 122 XP drop entry-glide
    // (parent container is already visible, and this dynamic child enters with steady vertical motion
    // at `next_kf` within 0.85s).
    if !cur_visible {
        if group_id != 122 || d.is_none() {
            return None;
        }
        let next = next_kf?;
        let dt_to_next = next.t - t;
        if !next.present || next.hidden || dt_to_next <= 0.0 || dt_to_next > 0.85 {
            return None;
        }
        let next_next = kfs.get(next_idx + 1)?;
        let step_dt = next_next.t - next.t;
        if !next_next.present
            || next_next.hidden
            || !(0.05..=1.25).contains(&step_dt)
            || !next.same_identity(next_next)
        {
            return None;
        }
        let dy = (next_next.at[1] - next.at[1]) as f32;
        if dy.abs() < 8.0 || dy.abs() > 240.0 {
            return None;
        }
        let vy = (dy / step_dt as f32).clamp(-240.0, 240.0);
        let y_now = next.at[1] as f32 + vy * (t - next.t) as f32;
        let h_now = next.at[3] as f32;
        if y_now + h_now <= 0.0 || y_now >= parent_orig_h.max(1) as f32 {
            return None;
        }
        let comp = next.comp.as_ref()?;
        return Some((
            Cow::Borrowed(comp),
            [next.at[0] as f32, y_now, next.at[2] as f32, h_now],
            next.alpha,
        ));
    }

    let c = cur_comp.unwrap();
    let mut at_f = [c.at[0] as f32, c.at[1] as f32, c.at[2] as f32, c.at[3] as f32];
    let mut alpha = c.alpha;

    let Some(prev) = prev_kf else {
        return Some((Cow::Borrowed(c), at_f, alpha));
    };

    // Case B: Visible in both `prev` and `next` within 1.25s with identical content -> smooth linear interpolation.
    if let Some(next) = next_kf {
        let dt = next.t - prev.t;
        if next.present
            && !next.hidden
            && dt > 0.001
            && dt <= 1.25
            && prev.same_identity(next)
        {
            let frac = ((t - prev.t) / dt).clamp(0.0, 1.0) as f32;
            let dx = (next.at[0] - prev.at[0]) as f32;
            let dy = (next.at[1] - prev.at[1]) as f32;
            if dx.abs() <= 240.0 && dy.abs() <= 240.0 {
                at_f[0] = prev.at[0] as f32 + dx * frac;
                at_f[1] = prev.at[1] as f32 + dy * frac;
            }
            // Smooth XP progress bar fill width in Group 122.
            if group_id == 122
                && c.comp_type == 3
                && c.filled
                && prev.at[0] == next.at[0]
                && prev.at[1] == next.at[1]
                && prev.at[3] == next.at[3]
            {
                at_f[2] = prev.at[2] as f32 + (next.at[2] - prev.at[2]) as f32 * frac;
            }
            alpha = (prev.alpha as f32 + (next.alpha as f32 - prev.alpha as f32) * frac)
                .round()
                .clamp(0.0, 255.0) as u8;
            return Some((Cow::Borrowed(c), at_f, alpha));
        }
    }

    // Case C: Final visible tick before disappearing (or clip end) for a moving component -> continue smooth glide.
    let disappearing = match next_kf {
        Some(next) => (!next.present || next.hidden) && (next.t - prev.t) <= 1.25,
        None => group_id == 122 && d.is_some() && (t - prev.t) <= 1.0,
    };
    if disappearing {
        if let Some(pp) = next_idx.checked_sub(2).and_then(|i| kfs.get(i)) {
            let prev_dt = prev.t - pp.t;
            if pp.present
                && !pp.hidden
                && (0.05..=1.25).contains(&prev_dt)
                && pp.same_identity(prev)
            {
                let dx = (prev.at[0] - pp.at[0]) as f32;
                let dy = (prev.at[1] - pp.at[1]) as f32;
                let moved = dx.abs() + dy.abs();
                if (4.0..=240.0).contains(&moved) {
                    let vx = (dx / prev_dt as f32).clamp(-240.0, 240.0);
                    let vy = (dy / prev_dt as f32).clamp(-240.0, 240.0);
                    let dt_el = (t - prev.t).clamp(0.0, 1.0) as f32;
                    at_f[0] = prev.at[0] as f32 + vx * dt_el;
                    at_f[1] = prev.at[1] as f32 + vy * dt_el;
                }
            }
        }
    }

    Some((Cow::Borrowed(c), at_f, alpha))
}

fn draw_group(
    ctx: &mut DrawCtx<'_>,
    group_id: u32,
    host_rect: Rect,
    host_orig_size: (i32, i32),
    clip: Rect,
    depth: u8,
) {
    if depth > 12 || clip.w <= 0 || clip.h <= 0 {
        return;
    }
    let Some(group) = ctx.state.groups.get(&group_id) else {
        return;
    };
    if group.withheld {
        return;
    }

    // Build parent -> children adjacency list preserving exact draw order from `group.comps`.
    // Key `(parent_k, is_static_parent)`:
    // - Static comp `(k, None)` with `parent: None` -> root of this group (`None`)
    // - Static comp `(k, None)` with `parent: Some(pk)` -> child of static `pk`
    // - Dynamic comp `(k, Some(d))` -> child of static `k`
    let mut roots: Vec<usize> = Vec::new();
    let mut children_of: HashMap<u32, Vec<usize>> = HashMap::new();
    for (i, c) in group.comps.iter().enumerate() {
        if c.d.is_some() {
            children_of.entry(c.k).or_default().push(i);
        } else if let Some(pk) = c.parent {
            if pk >= 0 && group.index.contains_key(&(pk as u32, None)) {
                children_of.entry(pk as u32).or_default().push(i);
            } else {
                roots.push(i);
            }
        } else {
            roots.push(i);
        }
    }

    for idx in roots {
        draw_comp(
            ctx,
            group,
            idx,
            &children_of,
            host_rect,
            host_orig_size,
            [0, 0],
            clip,
            depth,
        );
    }
}

/// Map a widget's original `(x, y, w, h)` inside `orig_parent` onto `dst_parent`,
/// anchoring right/bottom panels cleanly to the edges of `960x540` (like Resizable OSRS).
fn anchor_rect_f(
    at: [f32; 4],
    dst_parent: Rect,
    orig_parent: (i32, i32),
    scroll: [i32; 2],
    scale: f32,
) -> Rect {
    let [ox, oy, ow, oh] = at;
    let x = ox - scroll[0] as f32;
    let y = oy - scroll[1] as f32;
    let (opw, oph) = (orig_parent.0.max(1) as f32, orig_parent.1.max(1) as f32);

    let scaled_pw = (opw * scale).round() as i32;
    let scaled_ph = (oph * scale).round() as i32;
    let resized_x = (dst_parent.w - scaled_pw).abs() > 4;
    let resized_y = (dst_parent.h - scaled_ph).abs() > 4;

    let (rx, rw) = if !resized_x {
        (
            dst_parent.x + (x * scale).round() as i32,
            (ow * scale).round() as i32,
        )
    } else if ow >= opw - 12.0 && ox <= 8.0 {
        // Full-width container expands to fill target parent width
        (dst_parent.x, dst_parent.w)
    } else if ox <= 8.0 && ow > opw * 0.6 && ow < opw - 12.0 {
        // Main playfield container minus right sidebar (e.g. 575 inside 790)
        let right_margin = ((opw - (ox + ow)) * scale).round() as i32;
        (
            dst_parent.x + (x * scale).round() as i32,
            (dst_parent.w - right_margin - (x * scale).round() as i32).max(1),
        )
    } else if ox + ow >= opw - 16.0 && ox > opw / 3.0 {
        // Right-edge anchored widget (minimap, orbs, side panel, tabs, XP tracker)
        let dist_from_right = ((opw - ox) * scale).round() as i32;
        (
            dst_parent.x + dst_parent.w - dist_from_right,
            (ow * scale).round() as i32,
        )
    } else {
        // Left-edge anchored widget (chatbox, left overlays)
        (
            dst_parent.x + (x * scale).round() as i32,
            (ow * scale).round() as i32,
        )
    };

    let (ry, rh) = if !resized_y {
        (
            dst_parent.y + (y * scale).round() as i32,
            (oh * scale).round() as i32,
        )
    } else if oh >= oph - 12.0 && oy <= 8.0 {
        (dst_parent.y, dst_parent.h)
    } else if oy <= 8.0 && oh > oph * 0.6 && oh < oph - 12.0 {
        let bottom_margin = ((oph - (oy + oh)) * scale).round() as i32;
        (
            dst_parent.y + (y * scale).round() as i32,
            (dst_parent.h - bottom_margin - (y * scale).round() as i32).max(1),
        )
    } else if oy + oh >= oph - 16.0 && oy > oph / 3.0 {
        // Bottom-edge anchored widget (chatbox, side panel, stone tabs)
        let dist_from_bottom = ((oph - oy) * scale).round() as i32;
        (
            dst_parent.y + dst_parent.h - dist_from_bottom,
            (oh * scale).round() as i32,
        )
    } else {
        (
            dst_parent.y + (y * scale).round() as i32,
            (oh * scale).round() as i32,
        )
    };

    Rect {
        x: rx,
        y: ry,
        w: rw.max(0),
        h: rh.max(0),
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_comp(
    ctx: &mut DrawCtx<'_>,
    group: &WidgetGroupState,
    idx: usize,
    children_of: &HashMap<u32, Vec<usize>>,
    parent_rect: Rect,
    parent_orig_size: (i32, i32),
    parent_scroll: [i32; 2],
    clip: Rect,
    depth: u8,
) {
    let raw_comp = &group.comps[idx];
    let Some((comp, at_f, eff_alpha)) = resolve_smooth_comp(
        ctx.comp_tracks,
        group.group,
        raw_comp.k,
        raw_comp.d,
        Some(raw_comp),
        parent_orig_size.1,
        ctx.t,
    ) else {
        return;
    };
    draw_resolved_comp(
        ctx,
        group,
        &comp,
        at_f,
        eff_alpha,
        children_of,
        parent_rect,
        parent_orig_size,
        parent_scroll,
        clip,
        depth,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_resolved_comp(
    ctx: &mut DrawCtx<'_>,
    group: &WidgetGroupState,
    comp: &WidgetComp,
    at_f: [f32; 4],
    eff_alpha: u8,
    children_of: &HashMap<u32, Vec<usize>>,
    parent_rect: Rect,
    parent_orig_size: (i32, i32),
    parent_scroll: [i32; 2],
    clip: Rect,
    depth: u8,
) {
    let rect = anchor_rect_f(at_f, parent_rect, parent_orig_size, parent_scroll, ctx.scale);
    let opacity = 255u8.saturating_sub(eff_alpha);

    match comp.comp_type {
        0 => {
            // Container layer: clip descendants whenever the container has a non-empty layout box
            // (including 0-height orb drain masks like `[27, 4, 26, 0]` where 0 height must clip everything!).
            let child_clip = if comp.at[2] > 0 || comp.at[3] > 0 {
                clip.intersect(rect)
            } else {
                clip
            };
            let orig_sz = (comp.at[2].max(1), comp.at[3].max(1));

            // Draw static/dynamic children of this layer
            if comp.d.is_none() {
                let mut drawn_dynamic: Vec<u32> = Vec::new();
                if let Some(kids) = children_of.get(&comp.k) {
                    for &kid_idx in kids {
                        if group.group == 122 {
                            if let Some(d) = group.comps[kid_idx].d {
                                drawn_dynamic.push(d);
                            }
                        }
                        draw_comp(
                            ctx,
                            group,
                            kid_idx,
                            children_of,
                            rect,
                            orig_sz,
                            comp.scroll,
                            child_clip,
                            depth + 1,
                        );
                    }
                }
                // Synthesize smooth entry-glide for any Group 122 XP drop dynamic child not yet present
                // in `group.comps` on its spawn tick.
                if group.group == 122 {
                    if let Some(all_ds) = ctx.xp_dynamic_children.get(&comp.k) {
                        for &d in all_ds {
                            if drawn_dynamic.contains(&d) {
                                continue;
                            }
                            if let Some((synth, sat_f, salpha)) = resolve_smooth_comp(
                                ctx.comp_tracks,
                                122,
                                comp.k,
                                Some(d),
                                None,
                                orig_sz.1,
                                ctx.t,
                            ) {
                                draw_resolved_comp(
                                    ctx,
                                    group,
                                    &synth,
                                    sat_f,
                                    salpha,
                                    children_of,
                                    rect,
                                    orig_sz,
                                    comp.scroll,
                                    child_clip,
                                    depth + 1,
                                );
                            }
                        }
                    }
                }
                // Draw any mounted child interface groups attached to `(group.group, comp.k)`
                if let Some(sub_groups) = ctx.mounted.get(&(group.group, comp.k)) {
                    for &sg in sub_groups {
                        draw_group(ctx, sg, rect, orig_sz, child_clip, depth + 1);
                    }
                }
            }
        }
        3 => {
            // Rectangle (filled or 1px outline)
            if opacity > 0 && rect.w > 0 && rect.h > 0 {
                let col = [
                    ((comp.color >> 16) & 0xFF) as u8,
                    ((comp.color >> 8) & 0xFF) as u8,
                    (comp.color & 0xFF) as u8,
                ];
                if comp.filled {
                    draw_rect_filled_clipped(ctx.fb, rect, clip, col, opacity);
                } else {
                    draw_rect_outline_clipped(ctx.fb, rect, clip, col, opacity);
                }
            }
        }
        4 => {
            // Text
            if opacity > 0 && !comp.text.is_empty() && rect.w > 0 && rect.h > 0 {
                let fid = if comp.font >= 0 {
                    comp.font as u32
                } else {
                    494
                };
                if let Some(font) = ctx.assets.font(fid) {
                    let base_col = [
                        ((comp.color >> 16) & 0xFF) as u8,
                        ((comp.color >> 8) & 0xFF) as u8,
                        (comp.color & 0xFF) as u8,
                    ];
                    draw_osrs_widget_text(
                        ctx.fb,
                        &font,
                        &comp.text,
                        rect,
                        clip,
                        base_col,
                        comp.align,
                        comp.shadow,
                        opacity,
                    );
                }
            }
        }
        5 => {
            // Graphic sprite or Inventory/Equipment 3D item icon
            if opacity > 0 && rect.w > 0 && rect.h > 0 {
                // Special case: Group 164/161 minimap circular surface (`sprite 1178`) & rotating compass (`sprite 1179`)
                if comp.sprite == 1178 && rect.w >= 80 && rect.h >= 80 {
                    draw_minimap_circle(
                        ctx.fb,
                        ctx.rec,
                        ctx.palette,
                        ctx.minimap_grids,
                        ctx.actor_positions,
                        ctx.cam_yaw_2048,
                        ctx.t,
                        rect,
                        clip,
                    );
                    return;
                }
                if comp.sprite == 1179 || comp.sprite == 1184 {
                    if let Some(frames) = ctx.assets.sprites(169) {
                        if let Some(sp) = frames.first() {
                            draw_sprite_rotated(
                                ctx.fb,
                                sp,
                                rect,
                                clip,
                                ctx.cam_yaw_2048,
                                opacity,
                            );
                            return;
                        }
                    }
                }

                if let Some((item_id, qty, border)) = comp.item {
                    if let Some(icon) = get_or_render_item_icon(
                        ctx.item_icons,
                        ctx.assets,
                        ctx.palette,
                        item_id,
                        border,
                    ) {
                        draw_sprite_scaled_clipped(
                            ctx.fb,
                            &icon,
                            rect,
                            clip,
                            false,
                            0,
                            opacity,
                            ctx.scale,
                        );
                        if qty > 1 {
                            let (qtext, qcol) = format_item_qty(qty);
                            if let Some(font) = ctx.assets.font(494) {
                                draw_osrs_widget_text(
                                    ctx.fb,
                                    &font,
                                    &qtext,
                                    Rect {
                                        x: rect.x + 1,
                                        y: rect.y + 1,
                                        w: rect.w,
                                        h: 12,
                                    },
                                    clip,
                                    qcol,
                                    [0, 0, 0],
                                    true,
                                    opacity,
                                );
                            }
                        }
                    }
                } else if comp.sprite >= 0 {
                    if let Some(frames) = ctx.assets.sprites(comp.sprite as u32) {
                        if let Some(sp) = frames.first() {
                            draw_sprite_scaled_clipped(
                                ctx.fb,
                                sp,
                                rect,
                                clip,
                                comp.tile,
                                comp.flip,
                                opacity,
                                ctx.scale,
                            );
                        }
                    }
                }
            }
        }
        9 if opacity > 0 => {
            // Line
            let col = [
                ((comp.color >> 16) & 0xFF) as u8,
                ((comp.color >> 8) & 0xFF) as u8,
                (comp.color & 0xFF) as u8,
            ];
            draw_line_clipped(
                ctx.fb,
                rect.x,
                rect.y,
                rect.x + rect.w,
                rect.y + rect.h,
                clip,
                col,
                opacity,
            );
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_minimap_circle(
    fb: &mut FrameBuffer,
    rec: &Recording,
    palette: &[[u8; 3]],
    minimap_grids: &[Option<[MinimapPlaneGrid; 4]>],
    actor_positions: &HashMap<&str, [f32; 3]>,
    cam_yaw_2048: f32,
    t: f64,
    rect: Rect,
    clip: Rect,
) {
    let scene_idx = rec.scene_index_at(t);
    let scene = &rec.scenes[scene_idx];
    let cx = rect.x as f32 + rect.w as f32 * 0.5;
    let cy = rect.y as f32 + rect.h as f32 * 0.5;
    let radius = (rect.w.min(rect.h) as f32 * 0.5 - 2.0).max(8.0);
    let r2 = radius * radius;

    let player_plane = scene
        .actors
        .get("player")
        .and_then(|a| rec.sample_actor(a, t))
        .map(|s| s.plane.clamp(0, 3))
        .unwrap_or(0);
    let (px, py, pplane) = actor_positions
        .get("player")
        .map(|p| (p[0] / 128.0, p[2] / 128.0, player_plane))
        .unwrap_or((scene.base_x as f32 + 52.0, scene.base_y as f32 + 52.0, player_plane));

    let yaw_rad = cam_yaw_2048 * (std::f32::consts::TAU / 2048.0);
    let cos_y = yaw_rad.cos();
    let sin_y = yaw_rad.sin();
    let px_per_tile = (radius / 18.0).clamp(2.5, 4.5);
    let inv_px_per_tile = 1.0 / px_per_tile;
    let step_x_dx = cos_y * inv_px_per_tile;
    let step_x_dy = sin_y * inv_px_per_tile;

    let x0 = (rect.x).max(clip.x).max(0);
    let y0 = (rect.y).max(clip.y).max(0);
    let x1 = (rect.x + rect.w).min(clip.x + clip.w).min(fb.width as i32);
    let y1 = (rect.y + rect.h).min(clip.y + clip.h).min(fb.height as i32);

    let fast_grid = minimap_grids
        .get(scene_idx)
        .and_then(|opt| opt.as_ref())
        .map(|planes| &planes[pplane.clamp(0, 3) as usize]);

    if let Some(grid) = fast_grid {
        for sy in y0..y1 {
            let dy = sy as f32 - cy;
            let dy2 = dy * dy;
            if dy2 > r2 {
                continue;
            }
            let row = (sy as usize) * fb.width;
            let base_lx = dy * step_x_dy;
            let base_ly = dy * step_x_dx;
            for sx in x0..x1 {
                let dx = sx as f32 - cx;
                if dx * dx + dy2 > r2 {
                    continue;
                }
                let local_x = dx * step_x_dx + base_lx;
                let local_y = -dx * step_x_dy + base_ly;
                let tx = (px + local_x).floor() as i32;
                let ty = (py - local_y).floor() as i32;
                let col = grid.get(tx, ty);
                let p = (row + sx as usize) * 3;
                fb.rgb[p] = col[0];
                fb.rgb[p + 1] = col[1];
                fb.rgb[p + 2] = col[2];
            }
        }
    } else {
        for sy in y0..y1 {
            let dy = sy as f32 - cy;
            let dy2 = dy * dy;
            if dy2 > r2 {
                continue;
            }
            let row = (sy as usize) * fb.width;
            for sx in x0..x1 {
                let dx = sx as f32 - cx;
                if dx * dx + dy2 > r2 {
                    continue;
                }
                // Map screen (dx, dy) into rotated world tile offset around player
                let local_x = (dx * cos_y + dy * sin_y) * inv_px_per_tile;
                let local_y = (-dx * sin_y + dy * cos_y) * inv_px_per_tile;
                let tx = (px + local_x).floor() as i32;
                let ty = (py - local_y).floor() as i32;

                let phys = scene.terrain.tile_plane(tx, ty, pplane);
                let tile = scene
                    .terrain
                    .tiles
                    .get(&(tx, ty, phys))
                    .or_else(|| scene.terrain.tiles.get(&(tx, ty, pplane)));
                let col = match tile {
                    Some(TileEntry::Paint { sw, .. }) if *sw != 12345678 => {
                        palette[(*sw as usize) & 0xFFFF]
                    }
                    Some(TileEntry::Shaped { faces, .. }) => faces
                        .first()
                        .filter(|f| f.0 != 12345678)
                        .map(|f| palette[(f.0 as usize) & 0xFFFF])
                        .unwrap_or([22, 20, 22]),
                    _ => [18, 16, 18],
                };
                let p = (row + sx as usize) * 3;
                fb.rgb[p] = col[0];
                fb.rgb[p + 1] = col[1];
                fb.rgb[p + 2] = col[2];
            }
        }
    }

    // Draw NPC dots (yellow) and player dot (white) on minimap
    for (&aid, pos) in actor_positions {
        let dtx = pos[0] / 128.0 - px;
        let dty = pos[2] / 128.0 - py;
        // Inverse rotate into minimap screen coords
        let mx = (dtx * cos_y + dty * sin_y) * px_per_tile;
        let my = (dtx * sin_y - dty * cos_y) * px_per_tile;
        if mx * mx + my * my > (radius - 4.0) * (radius - 4.0) {
            continue;
        }
        let dot_x = (cx + mx).round() as i32;
        let dot_y = (cy + my).round() as i32;
        let col = if aid == "player" {
            [255, 255, 255]
        } else {
            [255, 235, 45]
        };
        draw_rect_filled_clipped(
            fb,
            Rect {
                x: dot_x - 2,
                y: dot_y - 2,
                w: 4,
                h: 4,
            },
            clip,
            [15, 15, 15],
            255,
        );
        draw_rect_filled_clipped(
            fb,
            Rect {
                x: dot_x - 1,
                y: dot_y - 1,
                w: 2,
                h: 2,
            },
            clip,
            col,
            255,
        );
    }
}

fn draw_sprite_rotated(
    fb: &mut FrameBuffer,
    sp: &SpriteFrame,
    rect: Rect,
    clip: Rect,
    yaw_2048: f32,
    opacity: u8,
) {
    if sp.width == 0 || sp.height == 0 || rect.w <= 0 || rect.h <= 0 {
        return;
    }
    let cx = rect.x as f32 + rect.w as f32 * 0.5;
    let cy = rect.y as f32 + rect.h as f32 * 0.5;
    let scx = sp.width as f32 * 0.5;
    let scy = sp.height as f32 * 0.5;
    let inv_sx = sp.width as f32 / rect.w as f32;
    let inv_sy = sp.height as f32 / rect.h as f32;
    let ang = -yaw_2048 * (std::f32::consts::TAU / 2048.0);
    let cos_a = ang.cos();
    let sin_a = ang.sin();
    let op = opacity as u32;

    let x0 = rect.x.max(clip.x).max(0);
    let y0 = rect.y.max(clip.y).max(0);
    let x1 = (rect.x + rect.w).min(clip.x + clip.w).min(fb.width as i32);
    let y1 = (rect.y + rect.h).min(clip.y + clip.h).min(fb.height as i32);

    for py in y0..y1 {
        let dy = (py as f32 - cy) * inv_sy;
        let row = (py as usize) * fb.width;
        for px in x0..x1 {
            let dx = (px as f32 - cx) * inv_sx;
            let sx = (dx * cos_a - dy * sin_a + scx).floor() as i32;
            let sy = (dx * sin_a + dy * cos_a + scy).floor() as i32;
            if sx < 0 || sy < 0 || sx >= sp.width as i32 || sy >= sp.height as i32 {
                continue;
            }
            let [sr, sg, sb, sa] = sp.rgba[(sy as usize) * sp.width + (sx as usize)];
            if sa == 0 {
                continue;
            }
            let a = ((sa as u32) * op) / 255;
            if a == 0 {
                continue;
            }
            let p = (row + px as usize) * 3;
            blend_rgb(&mut fb.rgb[p..p + 3], [sr, sg, sb], a);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_sprite_scaled_clipped(
    fb: &mut FrameBuffer,
    sp: &SpriteFrame,
    rect: Rect,
    clip: Rect,
    tile: bool,
    flip: u8,
    opacity: u8,
    scale: f32,
) {
    if opacity == 0 || sp.width == 0 || sp.height == 0 || rect.w <= 0 || rect.h <= 0 {
        return;
    }
    let bounds = rect.intersect(clip).intersect(Rect {
        x: 0,
        y: 0,
        w: fb.width as i32,
        h: fb.height as i32,
    });
    if bounds.w <= 0 || bounds.h <= 0 {
        return;
    }
    let op = opacity as u32;
    let cw = sp.max_width.max(sp.width) as f32;
    let ch = sp.max_height.max(sp.height) as f32;

    if tile {
        let tile_w = (cw * scale).max(1.0);
        let tile_h = (ch * scale).max(1.0);
        for py in bounds.y..(bounds.y + bounds.h) {
            let ty = (((py - rect.y) as f32).rem_euclid(tile_h) / scale).floor() as i32;
            let sy = ty - sp.offset_y as i32;
            if sy < 0 || sy >= sp.height as i32 {
                continue;
            }
            let src_y = if (flip & 1) != 0 {
                sp.height - 1 - sy as usize
            } else {
                sy as usize
            };
            let src_row = src_y * sp.width;
            let dst_row = (py as usize) * fb.width;
            for px in bounds.x..(bounds.x + bounds.w) {
                let tx = (((px - rect.x) as f32).rem_euclid(tile_w) / scale).floor() as i32;
                let sx = tx - sp.offset_x as i32;
                if sx < 0 || sx >= sp.width as i32 {
                    continue;
                }
                let src_x = if (flip & 2) != 0 {
                    sp.width - 1 - sx as usize
                } else {
                    sx as usize
                };
                let [sr, sg, sb, sa] = sp.rgba[src_row + src_x];
                if sa == 0 {
                    continue;
                }
                let a = ((sa as u32) * op) / 255;
                if a == 0 {
                    continue;
                }
                let p = (dst_row + px as usize) * 3;
                blend_rgb(&mut fb.rgb[p..p + 3], [sr, sg, sb], a);
            }
        }
        return;
    }

    let inv_w = cw / rect.w as f32;
    let inv_h = ch / rect.h as f32;
    for py in bounds.y..(bounds.y + bounds.h) {
        let cy = ((py - rect.y) as f32 * inv_h).floor() as i32;
        let sy = cy - sp.offset_y as i32;
        if sy < 0 || sy >= sp.height as i32 {
            continue;
        }
        let src_y = if (flip & 1) != 0 {
            sp.height - 1 - sy as usize
        } else {
            sy as usize
        };
        let src_row = src_y * sp.width;
        let dst_row = (py as usize) * fb.width;
        for px in bounds.x..(bounds.x + bounds.w) {
            let cx = ((px - rect.x) as f32 * inv_w).floor() as i32;
            let sx = cx - sp.offset_x as i32;
            if sx < 0 || sx >= sp.width as i32 {
                continue;
            }
            let src_x = if (flip & 2) != 0 {
                sp.width - 1 - sx as usize
            } else {
                sx as usize
            };
            let [sr, sg, sb, sa] = sp.rgba[src_row + src_x];
            if sa == 0 {
                continue;
            }
            let a = ((sa as u32) * op) / 255;
            if a == 0 {
                continue;
            }
            let p = (dst_row + px as usize) * 3;
            blend_rgb(&mut fb.rgb[p..p + 3], [sr, sg, sb], a);
        }
    }
}

fn draw_rect_filled_clipped(
    fb: &mut FrameBuffer,
    rect: Rect,
    clip: Rect,
    col: [u8; 3],
    opacity: u8,
) {
    let b = rect.intersect(clip).intersect(Rect {
        x: 0,
        y: 0,
        w: fb.width as i32,
        h: fb.height as i32,
    });
    if b.w <= 0 || b.h <= 0 || opacity == 0 {
        return;
    }
    let a = opacity as u32;
    for y in b.y..(b.y + b.h) {
        let row = (y as usize) * fb.width;
        for x in b.x..(b.x + b.w) {
            let p = (row + x as usize) * 3;
            blend_rgb(&mut fb.rgb[p..p + 3], col, a);
        }
    }
}

fn draw_rect_outline_clipped(
    fb: &mut FrameBuffer,
    rect: Rect,
    clip: Rect,
    col: [u8; 3],
    opacity: u8,
) {
    if rect.w <= 0 || rect.h <= 0 || opacity == 0 {
        return;
    }
    draw_rect_filled_clipped(fb, Rect { x: rect.x, y: rect.y, w: rect.w, h: 1 }, clip, col, opacity);
    draw_rect_filled_clipped(
        fb,
        Rect { x: rect.x, y: rect.y + rect.h - 1, w: rect.w, h: 1 },
        clip,
        col,
        opacity,
    );
    draw_rect_filled_clipped(fb, Rect { x: rect.x, y: rect.y, w: 1, h: rect.h }, clip, col, opacity);
    draw_rect_filled_clipped(
        fb,
        Rect { x: rect.x + rect.w - 1, y: rect.y, w: 1, h: rect.h },
        clip,
        col,
        opacity,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_line_clipped(
    fb: &mut FrameBuffer,
    mut x0: i32,
    mut y0: i32,
    x1: i32,
    y1: i32,
    clip: Rect,
    col: [u8; 3],
    opacity: u8,
) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let a = opacity as u32;
    let b = clip.intersect(Rect {
        x: 0,
        y: 0,
        w: fb.width as i32,
        h: fb.height as i32,
    });
    for _ in 0..4096 {
        if x0 >= b.x && x0 < b.x + b.w && y0 >= b.y && y0 < b.y + b.h {
            let p = ((y0 as usize) * fb.width + x0 as usize) * 3;
            blend_rgb(&mut fb.rgb[p..p + 3], col, a);
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_osrs_widget_text(
    fb: &mut FrameBuffer,
    font: &OsrsFont,
    raw: &str,
    rect: Rect,
    clip: Rect,
    default_col: [u8; 3],
    align: [u8; 3],
    shadow: bool,
    opacity: u8,
) {
    let b = rect.intersect(clip).intersect(Rect {
        x: 0,
        y: 0,
        w: fb.width as i32,
        h: fb.height as i32,
    });
    if b.w <= 0 || b.h <= 0 || opacity == 0 {
        return;
    }

    // Parse `<br>` line breaks and `<col=RRGGBB>` / `</col>` color spans.
    let lines = parse_osrs_text_lines(raw, default_col);
    let line_h = if align[2] > 0 {
        align[2] as i32
    } else {
        (font.ascent as i32).max(10) + 2
    };
    let total_h = (lines.len() as i32) * line_h;

    let start_y = match align[1] {
        1 => rect.y + (rect.h - total_h) / 2,
        2 => rect.y + rect.h - total_h,
        _ => rect.y,
    };

    for (li, spans) in lines.iter().enumerate() {
        let line_w: i32 = spans
            .iter()
            .map(|(txt, _)| font.string_width(txt))
            .sum();
        let mut cx = match align[0] {
            1 => rect.x + (rect.w - line_w) / 2,
            2 => rect.x + rect.w - line_w,
            _ => rect.x,
        };
        let cy = start_y + (li as i32) * line_h;
        for (txt, col) in spans {
            for ch in txt.bytes() {
                let idx = ch as usize;
                if let Some(g) = font.glyphs.get(idx) {
                    if shadow {
                        draw_glyph_clipped(fb, g, cx + 1, cy + 1, b, [0, 0, 0], opacity);
                    }
                    draw_glyph_clipped(fb, g, cx, cy, b, *col, opacity);
                }
                cx += font.advances[idx] as i32;
            }
        }
    }
}

fn draw_glyph_clipped(
    fb: &mut FrameBuffer,
    glyph: &SpriteFrame,
    dst_x: i32,
    dst_y: i32,
    clip: Rect,
    col: [u8; 3],
    opacity: u8,
) {
    if glyph.width == 0 || glyph.height == 0 {
        return;
    }
    let base_x = dst_x + glyph.offset_x as i32;
    let base_y = dst_y + glyph.offset_y as i32;
    let op = opacity as u32;
    for sy in 0..glyph.height {
        let py = base_y + sy as i32;
        if py < clip.y || py >= clip.y + clip.h {
            continue;
        }
        let dst_row = (py as usize) * fb.width;
        let src_row = sy * glyph.width;
        for sx in 0..glyph.width {
            let px = base_x + sx as i32;
            if px < clip.x || px >= clip.x + clip.w {
                continue;
            }
            let sa = glyph.rgba[src_row + sx][3];
            if sa == 0 {
                continue;
            }
            let a = ((sa as u32) * op) / 255;
            if a == 0 {
                continue;
            }
            let p = (dst_row + px as usize) * 3;
            blend_rgb(&mut fb.rgb[p..p + 3], col, a);
        }
    }
}

fn parse_osrs_text_lines(raw: &str, default_col: [u8; 3]) -> Vec<Vec<(String, [u8; 3])>> {
    let mut lines: Vec<Vec<(String, [u8; 3])>> = vec![Vec::new()];
    let mut cur_col = default_col;
    let mut buf = String::new();
    let bytes = raw.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'<' {
            if let Some(rel_end) = raw[i..].find('>') {
                let tag = &raw[i + 1..i + rel_end];
                if !buf.is_empty() {
                    lines.last_mut().unwrap().push((std::mem::take(&mut buf), cur_col));
                }
                if tag.eq_ignore_ascii_case("br") {
                    lines.push(Vec::new());
                } else if tag.eq_ignore_ascii_case("/col") {
                    cur_col = default_col;
                } else if let Some(hex) = tag.strip_prefix("col=") {
                    if let Ok(v) = u32::from_str_radix(hex.trim(), 16) {
                        cur_col = [
                            ((v >> 16) & 0xFF) as u8,
                            ((v >> 8) & 0xFF) as u8,
                            (v & 0xFF) as u8,
                        ];
                    }
                }
                i += rel_end + 1;
                continue;
            }
        }
        if bytes[i] == b'@' {
            if let Some(rel_end) = raw[i + 1..].find('@') {
                let tag = &raw[i + 1..i + 1 + rel_end];
                if !tag.is_empty()
                    && tag.len() <= 20
                    && tag
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                {
                    if let Some(c) = resolve_at_color_tag(tag, default_col) {
                        if !buf.is_empty() {
                            lines.last_mut().unwrap().push((std::mem::take(&mut buf), cur_col));
                        }
                        cur_col = c;
                        i += rel_end + 2;
                        continue;
                    }
                }
            }
        }
        let ch = raw[i..].chars().next().unwrap();
        buf.push(ch);
        i += ch.len_utf8();
    }
    if !buf.is_empty() {
        lines.last_mut().unwrap().push((buf, cur_col));
    }
    lines
}

fn resolve_at_color_tag(tag: &str, default_col: [u8; 3]) -> Option<[u8; 3]> {
    let lower = tag.to_ascii_lowercase();
    match lower.as_str() {
        "red" | "lre" | "mes_hl_red" => Some([235, 65, 65]),
        "dre" => Some([180, 35, 35]),
        "gre" | "gr1" | "gr2" | "gr3" | "mes_hl_green" => Some([85, 225, 95]),
        "blu" | "dbl" | "mes_hl_blue" => Some([95, 165, 255]),
        "cya" => Some([80, 235, 235]),
        "yel" | "mes_hl_yellow" => Some([255, 235, 80]),
        "or1" | "or2" | "or3" | "mes_hl_orange" => Some([255, 165, 60]),
        "mag" | "pur" | "mes_hl_purple" => Some([210, 115, 245]),
        "whi" => Some([255, 255, 255]),
        "bla" | "str" | "col" => Some(default_col),
        _ if lower.starts_with("mes_hl_") => Some([245, 130, 90]),
        _ => None,
    }
}

fn format_item_qty(qty: i32) -> (String, [u8; 3]) {
    if qty >= 10_000_000 {
        (format!("{}M", qty / 1_000_000), [0, 255, 128])
    } else if qty >= 100_000 {
        (format!("{}K", qty / 1_000), [255, 255, 255])
    } else {
        (qty.to_string(), [255, 255, 0])
    }
}

/// Render an OSRS 36x32 inventory item icon from its 3D `ItemDef` model (memoized once per item).
fn get_or_render_item_icon(
    cache: &ItemIconCache,
    assets: &AssetStore,
    palette: &[[u8; 3]],
    item_id: u32,
    border: u8,
) -> Option<Arc<SpriteFrame>> {
    let key = (item_id, border);
    if let Some(v) = cache.lock().unwrap().get(&key) {
        return v.clone();
    }
    let rendered = render_item_icon_36x32(assets, palette, item_id, border).map(Arc::new);
    cache.lock().unwrap().insert(key, rendered.clone());
    rendered
}

fn render_item_icon_36x32(
    assets: &AssetStore,
    palette: &[[u8; 3]],
    item_id: u32,
    border: u8,
) -> Option<SpriteFrame> {
    let item = assets.item(item_id)?;
    if item.inventory_model < 0 {
        return None;
    }
    let mut md = (*assets.model(item.inventory_model as u32)?).clone();
    md.paint(
        &item.recolor_from,
        &item.recolor_to,
        &item.retexture_from,
        &item.retexture_to,
        item.full_recolor,
    );
    md.scale(item.resize_x, item.resize_y, item.resize_z);
    let lit = md.light(
        item.ambient + 64,
        item.contrast + 768,
        -50,
        -10,
        -50,
        palette,
        |tid| {
            if tid < 0 {
                0
            } else {
                assets.texture(tid as u32).map(|t| t.average_hsl).unwrap_or(64)
            }
        },
    );

    const W: usize = 36;
    const H: usize = 32;
    let mut fb = FrameBuffer::new(W, H, [0, 0, 0]);
    let zoom = item.zoom2d.max(100) as f32;
    let (sine, cosine) = trig_tables();
    let rx = (item.xan2d & 2047) as usize;
    let ry = (item.yan2d & 2047) as usize;
    let rz = (item.zan2d & 2047) as usize;
    let sx = sine[rx] as f32 / 65536.0;
    let cx = cosine[rx] as f32 / 65536.0;
    let sy = sine[ry] as f32 / 65536.0;
    let cy = cosine[ry] as f32 / 65536.0;
    let sz = sine[rz] as f32 / 65536.0;
    let cz = cosine[rz] as f32 / 65536.0;

    // Exact OSRS `ItemComposition.getSprite()` + `Model.drawFrustum()` projection:
    // - Full `1.0 * zoom2d` depth at focal=512 (centerX=16, centerY=16)
    // - Vertical centering via `model_height / 2` where OSRS `model.height = max(-vy)`
    // - Roll (`zan2d`) -> Yaw (`yan2d`) -> Translate `(xof2d, model_height/2 + sin(xan)*zoom + yof2d, cos(xan)*zoom + yof2d)` -> Pitch (`xan2d`)
    let model_height = lit.vy.iter().fold(0.0f32, |acc, &y| acc.max(-y));
    let var14 = sx * zoom;
    let var15 = cx * zoom;
    let tx = item.xof2d as f32;
    let ty = model_height * 0.5 + var14 + item.yof2d as f32;
    let tz = var15 + item.yof2d as f32;

    let mut cam = Camera::from_osrs(0.0, 0.0, 0.0, 0.0, 0.0, 512.0, W, H);
    cam.cx = 16.0;
    cam.cy = 16.0;

    let xform = |vi: usize| -> [f32; 3] {
        let mut x = lit.vx[vi];
        let mut y = lit.vy[vi];
        let mut z = lit.vz[vi];
        // 1. Z roll (zan2d)
        if rz != 0 {
            let nx = x * cz + y * sz;
            let ny = y * cz - x * sz;
            x = nx;
            y = ny;
        }
        // 2. Y yaw (yan2d)
        if ry != 0 {
            let nx = x * cy + z * sy;
            let nz = z * cy - x * sy;
            x = nx;
            z = nz;
        }
        // 3. Translate to frustum origin and apply X pitch (xan2d)
        let x3 = x + tx;
        let y3 = y + ty;
        let z3 = z + tz;
        let y_view = y3 * cx - z3 * sx;
        let z_view = y3 * sx + z3 * cx;
        [x3, y_view, z_view]
    };

    for f in &lit.faces {
        let tri = WorldTri {
            v0: xform(f.i1),
            v1: xform(f.i2),
            v2: xform(f.i3),
            c0: f.c1,
            c1: f.c2,
            c2: f.c3,
            alpha: f.alpha,
            tex_id: f.tex_id,
            uv0: f.uv1,
            uv1: f.uv2,
            uv2: f.uv3,
        };
        let tex = (f.tex_id >= 0)
            .then(|| assets.texture_pixels(f.tex_id as u32))
            .flatten();
        let tex_ref = tex.as_deref().map(|tp| (tp, 0.0, 0.0));
        fb.draw_world_tri_tex(&cam, &tri, tex_ref, false, 100_000.0, 200_000.0);
    }

    let mut rgba = vec![[0u8; 4]; W * H];
    for (i, dst) in rgba.iter_mut().enumerate() {
        if fb.depth[i] < f32::INFINITY {
            let p = i * 3;
            *dst = [fb.rgb[p], fb.rgb[p + 1], fb.rgb[p + 2], 255];
        }
    }

    // Classic OSRS 1px black outline around inventory items
    if border >= 1 {
        let mask: Vec<bool> = rgba.iter().map(|c| c[3] > 0).collect();
        for y in 0..H {
            for x in 0..W {
                let idx = y * W + x;
                if mask[idx] {
                    continue;
                }
                let touches = (x > 0 && mask[idx - 1])
                    || (x + 1 < W && mask[idx + 1])
                    || (y > 0 && mask[idx - W])
                    || (y + 1 < H && mask[idx + W]);
                if touches {
                    rgba[idx] = [12, 10, 10, 255];
                }
            }
        }
    }

    Some(SpriteFrame {
        offset_x: 0,
        offset_y: 0,
        width: W,
        height: H,
        max_width: W,
        max_height: H,
        rgba,
    })
}

#[inline]
fn blend_rgb(dst: &mut [u8], src: [u8; 3], a: u32) {
    if a >= 255 {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    } else {
        let ia = 255 - a;
        dst[0] = ((src[0] as u32 * a + dst[0] as u32 * ia) / 255) as u8;
        dst[1] = ((src[1] as u32 * a + dst[1] as u32 * ia) / 255) as u8;
        dst[2] = ((src[2] as u32 * a + dst[2] as u32 * ia) / 255) as u8;
    }
}

fn event_time(ev: &WidgetEvent) -> f64 {
    match ev {
        WidgetEvent::Canvas { t, .. } => *t,
        WidgetEvent::GroupUpdate { t, .. } => *t,
    }
}

fn push_comp_keyframe(
    tracks: &mut HashMap<(u32, u32, Option<u32>), Vec<CompKeyframe>>,
    key: (u32, u32, Option<u32>),
    kf: CompKeyframe,
) {
    let list = tracks.entry(key).or_default();
    if let Some(last) = list.last_mut() {
        if (last.t - kf.t).abs() <= 0.002 {
            *last = kf;
            return;
        }
    }
    list.push(kf);
}

fn record_widget_keyframes(
    t: f64,
    state: &HudState,
    ev: &WidgetEvent,
    tracks: &mut HashMap<(u32, u32, Option<u32>), Vec<CompKeyframe>>,
) {
    let WidgetEvent::GroupUpdate {
        group,
        whole,
        withheld,
        comps,
        ..
    } = ev
    else {
        return;
    };

    if *withheld || *whole {
        let keys_to_close: Vec<(u32, u32, Option<u32>)> = tracks
            .keys()
            .copied()
            .filter(|&(g, _, _)| g == *group)
            .collect();
        for key in keys_to_close {
            let still_present = !*withheld
                && state
                    .groups
                    .get(group)
                    .map(|gs| gs.index.contains_key(&(key.1, key.2)))
                    .unwrap_or(false);
            if !still_present {
                push_comp_keyframe(
                    tracks,
                    key,
                    CompKeyframe {
                        t,
                        present: false,
                        hidden: true,
                        comp_type: 0,
                        at: [0; 4],
                        alpha: 255,
                        text: String::new(),
                        sprite: -1,
                        item: None,
                        comp: None,
                    },
                );
            }
        }
        if *withheld {
            return;
        }
    }

    let Some(gs) = state.groups.get(group) else {
        return;
    };
    for p in comps {
        let key = (*group, p.k, p.d);
        if p.gone {
            push_comp_keyframe(
                tracks,
                key,
                CompKeyframe {
                    t,
                    present: false,
                    hidden: true,
                    comp_type: 0,
                    at: [0; 4],
                    alpha: 255,
                    text: String::new(),
                    sprite: -1,
                    item: None,
                    comp: None,
                },
            );
            continue;
        }
        if let Some(&idx) = gs.index.get(&(p.k, p.d)) {
            let c = &gs.comps[idx];
            push_comp_keyframe(
                tracks,
                key,
                CompKeyframe {
                    t,
                    present: true,
                    hidden: c.hidden,
                    comp_type: c.comp_type,
                    at: c.at,
                    alpha: c.alpha,
                    text: c.text.clone(),
                    sprite: c.sprite,
                    item: c.item,
                    comp: (*group == 122 && p.d.is_some()).then(|| c.clone()),
                },
            );
        }
    }
}

fn apply_widget_event(state: &mut HudState, ev: &WidgetEvent) {
    match ev {
        WidgetEvent::Canvas {
            width,
            height,
            resizable,
            ..
        } => {
            if *width > 0 && *height > 0 {
                state.canvas_w = *width;
                state.canvas_h = *height;
                state.resizable = *resizable;
            }
        }
        WidgetEvent::GroupUpdate {
            group,
            whole,
            withheld,
            parent,
            comps,
            ..
        } => {
            let entry = state
                .groups
                .entry(*group)
                .or_insert_with(|| WidgetGroupState {
                    group: *group,
                    ..Default::default()
                });
            if *whole {
                entry.comps.clear();
                entry.index.clear();
                entry.withheld = *withheld;
            }
            if parent.is_some() {
                entry.parent = *parent;
            }
            if *withheld {
                entry.withheld = true;
                return;
            }
            let mut removed_any = false;
            for p in comps {
                let key = (p.k, p.d);
                if p.gone {
                    if let Some(&idx) = entry.index.get(&key) {
                        entry.comps[idx].hidden = true;
                        removed_any = true;
                    }
                    continue;
                }
                if let Some(&idx) = entry.index.get(&key) {
                    entry.comps[idx].apply_patch(p);
                } else {
                    let mut c = WidgetComp {
                        k: p.k,
                        d: p.d,
                        ..Default::default()
                    };
                    c.apply_patch(p);
                    let new_idx = entry.comps.len();
                    entry.comps.push(c);
                    entry.index.insert(key, new_idx);
                }
            }
            if removed_any {
                entry.rebuild_index();
            }
        }
    }
}

fn render_click_indicators(fb: &mut FrameBuffer, rec: &Recording, t: f64) {
    const MAX_AGE: f64 = 0.42;
    let start = rec.clicks.partition_point(|c| c.t < t - MAX_AGE);
    let end = rec.clicks.partition_point(|c| c.t <= t);
    for c in &rec.clicks[start..end] {
        let age = (t - c.t) as f32;
        if (0.0..=0.42).contains(&age) {
            let cx = (c.norm_x * fb.width as f32).round() as i32;
            let cy = (c.norm_y * fb.height as f32).round() as i32;
            fb.draw_click_indicator(cx, cy, age, c.is_action);
        }
    }
}

fn render_boss_hp_bar(fb: &mut FrameBuffer, rec: &Recording, assets: &AssetStore, t: f64) {
    let idx = rec.boss_hp.partition_point(|e| e.t <= t);
    if idx == 0 {
        return;
    }
    let ev = &rec.boss_hp[idx - 1];
    if !ev.shown || ev.max_hp <= 0 {
        return;
    }

    let ratio = (ev.hp as f32 / ev.max_hp as f32).clamp(0.0, 1.0);
    let name = (ev.npc_id >= 0)
        .then(|| assets.npc(ev.npc_id as u32))
        .flatten()
        .map(|n| n.name.clone())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| if ev.is_boss { "Boss".into() } else { "Target".into() });
    let hp_text = format!("{} / {}", ev.hp.max(0), ev.max_hp);

    let vw = fb.width as i32;
    let bar_w = 240.min(vw - 40).max(120);
    let bar_h = 30;
    let x0 = (vw - bar_w) / 2;
    let y0 = 10;

    fb.fill_rect_alpha(x0 - 1, y0 - 1, bar_w + 2, bar_h + 2, [92, 82, 64], 235);
    fb.fill_rect_alpha(x0, y0, bar_w, bar_h, [24, 20, 16], 215);

    let track_x = x0 + 6;
    let track_y = y0 + 16;
    let track_w = bar_w - 12;
    let track_h = 10;
    fb.fill_rect_alpha(track_x, track_y, track_w, track_h, [145, 22, 22], 240);
    let fill_w = ((track_w as f32) * ratio).round() as i32;
    if fill_w > 0 {
        fb.fill_rect_alpha(track_x, track_y, fill_w.min(track_w), track_h, [36, 178, 52], 245);
    }

    let screen_clip = Rect {
        x: x0,
        y: y0,
        w: bar_w,
        h: bar_h,
    };
    if let Some(font) = assets.font(494) {
        draw_osrs_widget_text(
            fb,
            &font,
            &name,
            Rect {
                x: x0 + 4,
                y: y0 + 2,
                w: bar_w - 8,
                h: 13,
            },
            screen_clip,
            [255, 215, 110],
            [1, 0, 0],
            true,
            255,
        );
        draw_osrs_widget_text(
            fb,
            &font,
            &hp_text,
            Rect {
                x: track_x,
                y: track_y - 1,
                w: track_w,
                h: track_h + 2,
            },
            screen_clip,
            [255, 255, 255],
            [1, 1, 0],
            true,
            255,
        );
    } else {
        let nx = x0 + (bar_w - (name.len() as i32) * 6) / 2;
        fb.draw_text_5x7(nx.max(x0 + 4), y0 + 4, &name, 1, [255, 215, 110]);
        let hx = x0 + (bar_w - (hp_text.len() as i32) * 6) / 2;
        fb.draw_text_5x7(hx.max(x0 + 4), track_y + 2, &hp_text, 1, [255, 255, 255]);
    }
}

fn render_chatbox_overlay(
    fb: &mut FrameBuffer,
    rec: &Recording,
    assets: &AssetStore,
    t: f64,
    above_simple_hud_bar: bool,
) {
    let end = rec.chatbox.partition_point(|c| c.t <= t);
    if end == 0 {
        return;
    }
    let mut lines: Vec<&crate::e4d::ChatboxLine> = Vec::with_capacity(5);
    for line in rec.chatbox[..end].iter().rev() {
        if t - line.t > 25.0 {
            break;
        }
        lines.push(line);
        if lines.len() >= 5 {
            break;
        }
    }
    if lines.is_empty() {
        return;
    }
    lines.reverse();

    let vw = fb.width as i32;
    let vh = fb.height as i32;
    let box_w = 430.min(vw - 240).max(200);
    let line_h = 13;
    let box_h = (lines.len() as i32) * line_h + 10;
    let x0 = 10;
    let bottom_pad = if above_simple_hud_bar { 46 } else { 10 };
    let y0 = (vh - box_h - bottom_pad).max(8);

    fb.fill_rect_alpha(x0 - 1, y0 - 1, box_w + 2, box_h + 2, [78, 68, 52], 210);
    fb.fill_rect_alpha(x0, y0, box_w, box_h, [20, 18, 16], 185);

    let clip = Rect {
        x: x0 + 4,
        y: y0 + 2,
        w: box_w - 8,
        h: box_h - 4,
    };
    let font = assets.font(494);
    for (i, line) in lines.iter().enumerate() {
        let ly = y0 + 5 + (i as i32) * line_h;
        let col = match line.kind.as_str() {
            "public" | "PUBLICCHAT" => [145, 200, 255],
            "clan" | "friendschat" | "CLAN_CHAT" => [165, 240, 170],
            "broadcast" | "BROADCAST" => [255, 205, 95],
            _ => [235, 232, 224],
        };
        if let Some(ref f) = font {
            draw_osrs_widget_text(
                fb,
                f,
                &line.text,
                Rect {
                    x: x0 + 6,
                    y: ly,
                    w: box_w - 12,
                    h: line_h,
                },
                clip,
                col,
                [0, 0, 0],
                true,
                255,
            );
        } else {
            let trimmed: String = line.text.chars().take(((box_w - 12) / 6) as usize).collect();
            fb.draw_text_5x7(x0 + 6, ly + 2, &trimmed, 1, col);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_xp_kf(t: f64, present: bool, hidden: bool, y: i32, text: &str) -> CompKeyframe {
        let comp = present.then(|| WidgetComp {
            k: 18,
            d: Some(0),
            comp_type: 4,
            hidden,
            at: [0, y, 50, 25],
            text: text.to_string(),
            ..Default::default()
        });
        CompKeyframe {
            t,
            present,
            hidden,
            comp_type: 4,
            at: [0, y, 50, 25],
            alpha: 0,
            text: text.to_string(),
            sprite: -1,
            item: None,
            comp,
        }
    }

    #[test]
    fn resolve_smooth_comp_interpolates_xp_drop_entry_flight_and_exit() {
        let mut tracks: HashMap<(u32, u32, Option<u32>), Vec<CompKeyframe>> = HashMap::new();
        tracks.insert(
            (122, 18, Some(0)),
            vec![
                mk_xp_kf(0.0, true, true, 0, ""),
                mk_xp_kf(2.4, true, false, 105, "360"),
                mk_xp_kf(3.0, true, false, 45, "360"), // vy = -100 px/s
                mk_xp_kf(3.6, true, false, -15, "360"),
                mk_xp_kf(4.2, true, true, -15, "360"),
            ],
        );

        // 1. Entry glide at t = 2.0s (0.4s before t=2.4s): y = 105 + (-100)*(-0.4) = 145
        let hidden_cur = WidgetComp {
            k: 18,
            d: Some(0),
            comp_type: 4,
            hidden: true,
            at: [0, 0, 50, 25],
            ..Default::default()
        };
        let (c_entry, at_entry, _) =
            resolve_smooth_comp(&tracks, 122, 18, Some(0), Some(&hidden_cur), 182, 2.0)
                .expect("XP drop should glide in on spawn tick");
        assert_eq!(c_entry.text, "360");
        assert!((at_entry[1] - 145.0).abs() < 0.1, "got y={}", at_entry[1]);

        // 2. Mid-flight linear interpolation at t = 2.7s (halfway between 105 and 45 -> 75)
        let vis_cur = WidgetComp {
            k: 18,
            d: Some(0),
            comp_type: 4,
            hidden: false,
            at: [0, 105, 50, 25],
            text: "360".into(),
            ..Default::default()
        };
        let (_, at_mid, _) =
            resolve_smooth_comp(&tracks, 122, 18, Some(0), Some(&vis_cur), 182, 2.7)
                .expect("XP drop should interpolate between ticks");
        assert!((at_mid[1] - 75.0).abs() < 0.1, "got y={}", at_mid[1]);

        // 3. Exit glide at t = 3.7s (0.1s after last visible tick at y=-15, vy=-100 -> -25)
        let last_cur = WidgetComp {
            k: 18,
            d: Some(0),
            comp_type: 4,
            hidden: false,
            at: [0, -15, 50, 25],
            text: "360".into(),
            ..Default::default()
        };
        let (_, at_exit, _) =
            resolve_smooth_comp(&tracks, 122, 18, Some(0), Some(&last_cur), 182, 3.7)
                .expect("XP drop should keep gliding on exit tick");
        assert!((at_exit[1] - (-25.0)).abs() < 0.1, "got y={}", at_exit[1]);
    }

    #[test]
    fn resolve_smooth_comp_never_interpolates_stationary_tooltip() {
        let mut tracks: HashMap<(u32, u32, Option<u32>), Vec<CompKeyframe>> = HashMap::new();
        tracks.insert(
            (122, 25, Some(2)),
            vec![
                mk_xp_kf(4.8, true, false, 1, "Sailing"),
                mk_xp_kf(5.4, true, false, 1, "Sailing"),
                mk_xp_kf(6.0, false, true, 1, "Sailing"),
            ],
        );
        let hidden_cur = WidgetComp {
            k: 25,
            d: Some(2),
            comp_type: 4,
            hidden: true,
            ..Default::default()
        };
        // Stationary tooltip must NOT synthesize an entry glide before t=4.8s.
        assert!(resolve_smooth_comp(&tracks, 122, 25, Some(2), Some(&hidden_cur), 182, 4.5).is_none());
    }
}
