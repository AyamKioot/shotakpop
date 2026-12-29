# HANDOFF MEMORY — Full Context & Technical Knowledge Base (Roblox R15 Motion Capture & Emotes)

> **Purpose:** This file transfers the **complete memory, user preferences, environment architecture, bug fixes, project history, and current status** from the previous Antigravity conversation to a new Antigravity account/session so work can resume seamlessly with zero loss of context.

---

## 1. User Profile, Language & Hard Constraints

- **Language:** Always respond in **Bahasa Indonesia** (casual/clear technical Indonesian).
- **Device Constraint:** The user works **exclusively on an Android phone** (no PC/laptop).
  - Run **all** video analysis, pose tracking, Blender headless retargeting, rendering, QA, preview generation, and ZIP packaging inside the **remote Linux VM**.
  - **NEVER** ask the user to run Blender, Python, terminal commands, or desktop apps locally.
  - **NEVER** give the user a raw `localhost` URL as a final preview (remote VM localhost is unreachable from their phone). Always deliver a **self-contained standalone `.html` artifact** (with embedded real FBX-evaluated JSON + base64 downloadable assets) and downloadable files/ZIP.
- **Honesty & Verification Rules:**
  - Never fabricate motion tracking, accuracy percentages, or test results. Every metric must cite its formula, units, and source JSON.
  - Clearly separate: **(1) directly measured/tested in remote Blender/Python/browser**, **(2) estimated from monocular video/priors**, and **(3) untested in desktop Roblox Studio**.
  - Never claim an emote has been tested in Roblox Studio or accepted by Roblox Marketplace.
  - Never publish to Marketplace, perform paid uploads, or log into the user's Roblox account without explicit consent.
  - Never bypass CAPTCHAs, anti-bot gates, or IP blocks. If a TikTok URL is blocked by the VM IP, inform the user honestly and ask them to upload the original `.mp4` (or `.zip` containing `.mp4`).
- **Animation Quality Principles:**
  - Preserve original choreography, timing, accents, and energy — do not invent choreography, artificial endings, or unnecessary spins.
  - Keep duration strictly `< 10.0s` (Roblox Marketplace Emote specification).
  - Maintain baseline/backup versions; run iterative **AUDIT → IDENTIFY → FIX → RETARGET → RENDER → COMPARE → REVALIDATE** cycles; roll back regressions immediately; promote final candidates only on quantitative + visual evidence.
  - Official Roblox references:
    - https://create.roblox.com/docs/avatar/emotes/specifications
    - https://create.roblox.com/docs/avatar/emotes/export
    - https://create.roblox.com/docs/avatar/emotes/import

---

## 2. Remote Environment Setup & Critical Engineering Fixes

Run `bash env-setup.sh` at the repo root to recreate the exact verified toolchain on a fresh Ubuntu 24.04 Antigravity VM:

### Verified Toolchain
- **OS:** Ubuntu 24.04 Linux (remote VM)
- **Python:** 3.12 (pyenv `/opt/pyenv/shims/python3`)
  - `opencv-python-headless`, `mediapipe` (v1.5+ **Tasks API ONLY** — legacy `mp.solutions` does **NOT** exist), `numpy`, `scipy`, `yt-dlp`
- **System packages (apt):** `ffmpeg`, `blender` (4.0.2 headless), `python3-numpy`, `libgl1`, `libglib2.0-0`, `libegl1`, `libgles2`, `libsm6`, `libxext6`, `libxrender1`
- **MediaPipe Pose Models:** stored in `/home/antigravity/r15_mocap/models/`:
  - `pose_landmarker_heavy.task` (~30 MB — preferred for production tracking)
  - `pose_landmarker_full.task` (~9 MB — fallback)

### Hard-Won Bug Fixes (DO NOT REGRESS)
1. **Blender Headless FBX Exporter `ModuleNotFoundError: numpy`:**
   - Blender 4.0.2 uses system Python (`/usr/bin/python3`), NOT pyenv Python.
   - Fix: Install apt package `python3-numpy`, AND whenever launching `/usr/bin/blender` as a subprocess from pyenv Python, **strip all `PYENV_*` environment variables** and append `/usr/lib/python3/dist-packages` to `sys.path` inside Blender Python scripts.
2. **Coordinate System Mapping:**
   - MediaPipe 3D world landmarks `(x, y, z)` → Blender Z-up: `(x, z, -y)`
   - MediaPipe 3D world landmarks `(x, y, z)` → Preview Y-up: `(x, -y, -z)`
3. **HumanoidRootPart Local-Space Location:**
   - In Blender pose mode, `pb.location` on `HumanoidRootPart` is in **bone-local rest space**, NOT world space.
   - Always convert world delta `world_vec` via `rest_rot["HumanoidRootPart"].transposed() @ world_vec`.
   - When validating root world range in `validate_fbx23.py`, evaluate `arm.matrix_world @ pb.head` (never raw `pb.location`).
4. **Blender FBX Leaf-Bone Length Quirk (`0.48`):**
   - Re-importing an FBX exported with `add_leaf_bones=False` sets leaf bone lengths to `0.48` in Blender.
   - Fix: `export_preview_data23.py` uses `TRUE_R15_LENGTHS` and explicit `LeftFoot`/`RightFoot` local box axes `[0.15, 0.08, 0.23]` so rendered/evaluated soles sit flush at `y = 0`.
5. **Foot Rest Bones & Grounding:**
   - Level foot rest bones at `z = 0.04 m`, `FOOT_SOLE_OFFSET = 0.04 m`, foot direction `toe - heel` with pitch clamp.
   - **Jump-aware grounding (v3 / Emote #23):** NEVER pin the lowest foot to `Z = 0` on every frame (that erases real jumps!). Instead:
     - Pin planted feet cleanly to `Z = 0` and apply XY anti-slide **only** during `planted` spans.
     - During airborne jump spans (`takeoff → ascent → apex → descent`), elevate `HumanoidRootPart` smoothly following camera-compensated `pelvis_height_norm` + `floor_y_norm` shoe clearance with C1 takeoff/landing transitions and landing knee-flexion shock absorption.
6. **Head Orientation & Arm Continuity:**
   - Build anatomical head basis from ear-to-ear (`l_ear - r_ear`) and gaze (`nose - ear_mid`), scaling eye weight by eye visibility/confidence (critical when dancer wears cap & sunglasses).
   - Use continuous C1 pole blending + quaternion hemisphere continuity + adaptive SLERP smoothing (scaled by velocity & confidence, not global over-smoothing) to prevent arm twist flips without erasing sharp dance accents.
7. **Blender FBX Import Frame Shift (`+1`):**
   - Blender's FBX importer shifts frames `+1` (`1..200` → `2..201`). Validators and preview exporters account for this offset when aligning with `motion_data.json`.

---

## 3. Completed Projects Included in This Repository

### Project A (Latest — Primary): `r15_emote23_project/` — Emote #23 (`@gl_9986`)
- **Reference:** TikTok `https://vt.tiktok.com/ZStMkNkwW/` (`@gl_9986`, video ID `7722930862433750293`), provided by user via `374404-kecil.zip` → `r15_emote23_project/input/tiktok_ref_h264.mp4` (`1080×1920`, H.264 `yuv420p`, exact CFR `30.000 fps`, `417 frames` / `13.900s`).
- **Target Subject:** **Person A ONLY** — woman in black-and-white horizontal-striped shirt, black beanie/cap, black sunglasses, black shorts with `#23`, striped socks. Security guard (neon-yellow vest, right), man in black (left), and crowd behind are excluded (tracked solely for occlusion flags).
- **Selected Dance Segment:**
  - `start_frame = 181` (`6.033s`, 1 neutral frame before first prep at `f182`) → `end_frame = 380` (`12.667s`, clean upright planted finish before turning away).
  - **200 frames @ 30.0 FPS = `6.6667 seconds`** (`< 10.0s` Roblox spec, 0 invented ending).
- **Tracking & Identity Lock (`output/tracking_report.json`):**
  - `200/200` frames locked on Person A (**0 identity swaps**; `mean_id_score = 0.7984`, `mean_stripe_score = 0.8870`, `mean_head_dark_score = 0.9724`).
  - Major 12 joints: **`85.12%` `detected`**, `5.83%` `interpolated` (`<= 6f`), `9.04%` `reconstructed` (brief arm occlusions e.g. `f145–149` flagged explicitly).
  - Camera zoom-out/pan (`scale 1.000 → 0.773`, `dx = -81.4 px`) compensated via Lucas-Kanade + RANSAC on static floor/corridor (`121.3` mean inliers).
  - **3 visually verified jumps:**
    1. **Jump #1:** `prep f0 → takeoff f10 (0.33s) → apex f14 (0.47s) → landing f18 (0.60s) → recovery f29` (wide squat-tuck jump)
    2. **Jump #2:** `prep f88 → takeoff f96 (3.20s) → apex f99 (3.30s) → landing f103 (3.43s) → recovery f112`
    3. **Jump #3:** `prep f114 → takeoff f120 (4.00s) → apex f123 (4.10s) → landing f125 (4.17s) → recovery f131` (high right-knee kick hop)
- **Retargeting & 5 Refinement Cycles (`output/evaluation_report.md`):**
  - `ablation_no_jump` (v2 always-grounded): Composite **`35.70`** (`0/3` jumps cleared)
  - `baseline_v0`: Composite **`22.06`** (`34` planted float, `33.3 ms` timing err)
  - `cycle1_jump_root`: **`20.54`**
  - `cycle2_planted_ik`: **`14.27`** (`0` planted float, `0` floor pen)
  - `cycle3_arms_head`: **`13.76`**
  - `cycle4_polish`: **`12.42`**
  - `cycle4b_smooth1`: **REJECTED** (regressed RootAcc & Slide)
  - **`cycle5_final` (PROMOTED):** Composite **`12.29`** (**-44.3% vs baseline, -65.6% vs v2**):
    - `3D limb dir err = 1.97°`, `elbow = 1.88°`, `torso yaw/roll = 0.25°/0.18°`, `head pitch/roll = 0.44°/0.73°`, `wrist speed corr r = 0.8220`
    - `3/3` jumps cleared (`17.5 / 12.6 / 10.1 cm` mesh-sole clearance, `11.1 ms` mean timing err), `0` floor penetration, `0` planted float, `0/0` arm clips, `0.572 cm/f` planted slide, max rot jump `39.91°/f`.
- **Independent QA (`output/validation_report.md`):**
  - Blender 4.0.2 empty-scene FBX re-import: **16/16 PASS** (`0` warnings/failures, exact 16-bone R15, `169` F-curves, `33,800` keyframes, `0` NaN/Inf, `0.0` scale drift, `1e-6 m` limb drift).
  - Playwright Chromium Browser QA (`390×844` Android portrait + `1280×800` desktop): **25/25 PASS** on both `preview/index.html` and `artifacts/roblox_r15_emote23_preview.html` (`0` console/page errors).
  - **Untested:** Desktop Roblox Studio import, `Convert to Curve Animation`, Rthro/Layered Clothing check, Animation ID publish, Marketplace validator.

### Project B (Earlier Completed Emote): `r15_emote_project/` — First Emote (`@d.cidoriii`)
- **Reference:** TikTok `https://vt.tiktok.com/ZStRQM1VS/` (`@d.cidoriii`, video ID `7713548675074575624`), `r15_emote_project/input/reference_h264.mp4`.
- **Final Output (Cycle 4):** `r15_emote_project/output/emote.fbx`, `emote.blend`, `emote.glb`, `motion_data.json`, `tracking_preview.mp4`, `comparison_preview.mp4`, and standalone Android preview `artifacts/roblox_r15_emote_preview.html`.

---

## 4. Repository Directory Map

```text
shotakpop/
├── README.md                                  # Quick overview & copy-paste resume prompt
├── HANDOFF_MEMORY.md                          # THIS FILE (full memory & engineering rules)
├── env-setup.sh                               # One-command Ubuntu/Blender/MediaPipe setup + model download
├── artifacts/
│   ├── roblox_r15_emote23_preview.html        # Standalone Android 3D preview (Emote #23, 4.32 MB)
│   └── roblox_r15_emote_preview.html          # Standalone Android 3D preview (First Emote, 1.9 MB)
├── r15_emote23_project/                       # Main Project: Emote #23 (@gl_9986)
│   ├── input/tiktok_ref_h264.mp4              # Timing-preserving H.264 reference video
│   ├── scripts/                               # Full v3 pipeline (analyze, track, camera/jumps, retarget, evaluate, export, render, validate, package)
│   ├── rig/                                   # Verified 16-bone Roblox R15 template (.blend + spec JSON)
│   ├── baseline/                              # Frozen baseline FBX & eval report for A/B comparison
│   ├── preview/                               # Interactive web preview + FBX-evaluated JSON + trimmed ref_segment.mp4
│   ├── output/                                # Final emote.fbx, .blend, .glb, motion_data.json, tracking_report.json, videos, reports, final ZIP
│   ├── logs/                                  # ffprobe_report.json, env_smoke_test.json
│   ├── tracking/                              # tracking_overlay_sheet.jpg & test suite
│   ├── validation/                            # fbx_validation.json, browser_qa_report.json, zip_manifest.json, audit strips
│   └── candidates/cycle5_final/               # 3-way comparison sheet & final eval JSON
└── r15_emote_project/                         # Prior Project: First Emote (@d.cidoriii)
    ├── input/reference_h264.mp4
    ├── scripts/
    ├── preview/
    └── output/
```

*(Note: Ephemeral extracted frame dumps `frames/` (~163 MB) and intermediate rejected `candidates/` folders were excluded from Git to keep cloning fast and well within GitHub limits; all frames can be re-extracted in seconds via `scripts/analyze_video23.py`.)*

---

## 5. How the New Antigravity Agent Should Resume

When the user starts a session in a new Antigravity account with this repo attached:
1. Read this `HANDOFF_MEMORY.md` completely.
2. Run `bash env-setup.sh` to install system/Python dependencies and download `pose_landmarker_heavy.task` + `pose_landmarker_full.task` into `/home/antigravity/r15_mocap/models/`.
3. Verify `r15_emote23_project/output/emote.fbx` and scripts are accessible, and (if requested by the user) save the core rules & pipeline conventions from Sections 1–2 as a persistent custom skill so future chats remember them automatically.
4. Ask the user (in Bahasa Indonesia) what they want to do next: refine specific frames of Emote #23, start a new Roblox R15 emote from a new reference video, or prepare another export.
