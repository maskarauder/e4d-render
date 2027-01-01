# Third-Party Notices

`e4d-render` is an independent tool for rendering local `.e4d` Old School RuneScape
replays into MP4 videos. It is not made by, affiliated with, or endorsed by Jagex
Limited, RuneLite, or Embertide, Inc.

## Open-source attributions

The following BSD 2-Clause projects were referenced for OSRS cache decoding formats,
player recoloring tables, tile geometry, item icon projection, and `.e4d` replay
rendering conventions:

- **RuneLite** (<https://github.com/runelite/runelite>): cache archive/config opcode
  layouts (`net.runelite:cache`), `ItemSpriteFactory` lighting and 2D icon projection,
  and `SceneTileModel` tile-shape masks.
  Copyright (c) 2016-2017, Adam <Adam@sigterm.info>
- **3D Replay Recorder (`Zoinkwiz/3d-recorder`)** (<https://github.com/Zoinkwiz/3d-recorder>):
  `.e4d` / MCCR replay layout conventions (including raw `E4D v1` binary containers and
  `binary-v1` motion packets), `TileGeometry` masks, bridge height rules, `ReplayBoat`
  deck transforms, `ReplayActors` same-tile deduplication, `ReplayFaceOrder` model
  priority ordering, and `CacheModels` animation hand-slot overrides.
  Copyright (c) 2026, Zoinkwiz <https://github.com/Zoinkwiz>
- **osrscachereader (`Dezinater/osrscachereader`)** (<https://github.com/Dezinater/osrscachereader>):
  OSRS Maya skeletal animation (`Animaya`) keyframe curve, `Framemap` bone hierarchy,
  and linear-blend skinning math referenced in `src/cache/maya.rs`.
  Copyright (c) 2022, Dezinater
- **Creator's Kit** (<https://github.com/ScreteMonge/creators-kit>):
  `BODY_COLOURS` player appearance recoloring palettes in `src/cache/defs.rs`
  (adapted via `3d-recorder`'s `BodyColors.java`).
  Copyright (c) 2023, ScreteMonge
- **117 HD (`117HD/RLHD`)** (<https://github.com/117HD/RLHD>):
  BSD 2-Clause area/environment definitions, sky presets (`src/data/hd117_envs.json.gz`),
  astronomical solar/lunar daylight-cycle formulas, distance/ground fog curves,
  seasonal theme calendars/HSL rules, and colorblind compensation matrices referenced
  in `src/graphics.rs` and `src/raster.rs` (no third-party texture packs are bundled).
  Copyright (c) 2021, 117 <https://twitter.com/117scape>
  Copyright (c) 2022, Hooder <ahooder@protonmail.com>
  Copyright (c) 2020, Ben Poulson <https://github.com/benpoulson>
  Copyright (c) 2018, Adam <Adam@sigterm.info>

Each of the projects above is distributed under the BSD 2-Clause License:

```text
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## External tools and game assets

- **FFmpeg** (<https://ffmpeg.org/>): Invoked at runtime as an external subprocess to
  encode H.264/AAC MP4 output. `e4d-render` does not statically link FFmpeg libraries.
  If you redistribute an `ffmpeg` binary alongside `e4d-render`, include the license
  and source notice applicable to that FFmpeg build.
- **Old School RuneScape game assets**: `e4d-render` does not bundle Jagex assets.
  Game models, sprites, textures, fonts, and sound effects are fetched locally on
  demand from the OpenRS2 Archive (<https://archive.openrs2.org/>) for rendering your
  own gameplay replays. Old School RuneScape is a trademark of Jagex Limited; use of
  Jagex intellectual property is subject to Jagex's Fan Content Policy (non-commercial
  fan content; not endorsed by or affiliated with Jagex).
- **Rust crate dependencies**: Direct and transitive crate licenses are declared in
  `Cargo.toml` and `Cargo.lock`.
